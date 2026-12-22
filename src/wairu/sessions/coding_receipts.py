"""Crash receipts for recorded coding turns."""

from __future__ import annotations

import asyncio
import json
import math
import re
from copy import deepcopy
import sqlite3
from base64 import b64encode
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from pathlib import Path
from typing import Any

from wairu.plugins.base import ToolDefinition
from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED, WORKFLOW_REVIEW_REVISION_NOTICE
from wairu.sessions.approval_policy import HEADLESS_APPROVAL_CATALOG_VERSION, PERMISSION_MODES, parse_allowed_tools
from wairu.sessions.coding_pool import MAX_POOL_COOLDOWN_MS, cooldown_status
from wairu.sessions.coding_program_contract import (
    ACP_PROGRAM_TURN_VERSION,
    HEADLESS_PROGRAM_TURN_VERSION,
    PROGRAM_TOOL,
    PROGRAM_TURN_VERSION,
    owner_scope,
    program_editor_mode,
    valid_effect,
    valid_profile,
)
from wairu.sessions.context_observation import valid_context_observation
from wairu.sessions.context_retry_evidence import counted_context_input, measured_native_context_excess, native_context_api
from wairu.sessions.deferred_tools import (
    EAGER_TOOL_SCHEMA_TURN_VERSION, EXACT_TOOL_SEARCH_TURN_VERSION, REQUEST_TOOL_COMPACTION,
    SWARM_TOOL_SCHEMA_TURN_VERSION, TOOL_COMPACTION_EVENTS, TOOL_SCHEMA_FIELDS, TOOL_SCHEMA_TURN_VERSIONS,
    valid_tool_names, validate_worker_tool_schema,
)
from wairu.sessions.trace_context import context_pressure_fields
from wairu.sessions.conversation_index import conversation_positions
from wairu.sessions.conversation_index import pending_interactive_in as pending_interactive_in
from wairu.sessions.provider_failure import unconfirmed_buffered_failure
from wairu.sessions.editor_edit import valid_editor_apply
from wairu.sessions.editor_line_reader import EDITOR_READER_VERSION, READ_EDITOR_TOOL
from wairu.sessions.headless_compaction import (
    INTERACTIVE_COMPACTION_EVENT,
    INTERACTIVE_COMPACTION_SKIPPED,
    INTERACTIVE_TOKENIZER_FALLBACK_EVENT,
    ROLLING_COMPACTION_EVENTS,
    ROLLING_SKIP_EVENTS,
    ROLLING_TOKENIZER_FALLBACK_EVENTS,
    ROLLING_TOKENIZER_FALLBACK_REASONS,
    WORKER_COMPACTION_EVENT,
    WORKER_COMPACTION_SKIPPED,
    WORKER_TOKENIZER_FALLBACK_EVENT,
    prior_worker_prompt_tokens,
    rolling_after_context_retry,
    valid_headless_compaction_policy,
    valid_rolling_cut,
    valid_rolling_skip,
    valid_serving_feedback,
    worker_rolling_policy,
)
from wairu.sessions.saved_text_reads import (
    MAX_SAVED_TEXT_READS, SAVED_TEXT_READ_TOOL, file_feedback_policy, inherited_saved_text_roster, observe_saved_text_page,
    offloaded_file_feedback,
    retains_whole_file_source, saved_numbered_reads_enabled, saved_text_reads_enabled,
    saved_text_root, worker_saved_text_enabled,
    valid_retry_saved_text_roster, valid_saved_text_roster, valid_saved_text_source,
)
from wairu.sessions.saved_commands import (
    saved_commands_enabled,
    valid_retry_saved_command_roster,
    valid_saved_command_roster,
)
from wairu.sessions.headless_prompt import (
    HEADLESS_COMPACT_PROMPT_VERSIONS,
    HEADLESS_PROMPT_EVENT,
    HEADLESS_PROMPT_VERSIONS,
    HEADLESS_RECALL_PROMPT_VERSIONS,
    HEADLESS_TASK_PROMPT_VERSIONS,
    headless_recall_summary,
    validate_headless_prompt,
)
from wairu.sessions.journal import (
    JournalConflict,
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.mcp_output import MCP_OUTPUT_VERSION, compact_mcp_feedback, valid_mcp_inline_output, valid_mcp_output
from wairu.sessions.mcp_recovery import MCP_OWNER_RESULT, valid_mcp_catalog_names, validate_mcp_owner_result
from wairu.sessions.process_usage import valid_resource_usage
from wairu.sessions.required_check import (
    CHECK_FINISH_TURN_VERSIONS,
    CHECK_REMINDER_VERSIONS,
    CHECKPOINT_TURN_VERSIONS,
    CHECKPOINTS_TURN_VERSIONS,
    DEFERRED_CHECKPOINT_EVIDENCE_VERSIONS,
    FILE_READINESS_CHECK_EVIDENCE_VERSION,
    GATED_CHECKPOINT_EVIDENCE_VERSION,
    HEADLESS_CHECK_TURN_VERSIONS,
    PINNED_TIMEOUT_CHECK_TURN_VERSIONS,
    INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION,
    INTERACTIVE_CHECK_TURN_VERSIONS,
    INTERACTIVE_CHECKPOINT_TURN_VERSION,
    INTERACTIVE_CHECKPOINTS_TURN_VERSION,
    INTERACTIVE_READY_CHECKPOINTS_TURN_VERSION,
    INTERACTIVE_CHECK_FINISH_TURN_VERSION,
    INTERACTIVE_REQUIRED_CHECK_TURN_VERSION,
    INTERACTIVE_SMOKE_CHECK_TURN_VERSION,
    READY_CHECKPOINT_FIELDS,
    READY_CHECKPOINTS_TURN_VERSIONS,
    RESERVED_CHECK_TURN_VERSIONS,
    RESERVED_INTERACTIVE_CHECK_TURN_VERSION,
    SMOKE_CHECK_TURN_VERSIONS,
    base_check_evidence_policy,
    check_follows_rejected_proposal,
    check_follows_tool_stall,
    check_reminder_needed,
    checkpoint_ready_edit_paths,
    focused_correction_editor,
    matches_scoped_verifier_call,
    matches_verifier_call,
    observe_ready_files,
    readiness_result_sequence,
    required_check_evidence_version,
    required_check_report,
    smoke_check_report,
    valid_check_after_rounds,
    valid_check_command,
    valid_check_tail_lines,
    valid_check_timeout,
    verified_completion_evidence,
    valid_checkpoints,
    valid_ready_file_evidence,
    valid_required_check_evidence,
    verifier_arguments,
)
from wairu.sessions.shell_recovery import SHELL_OWNER_RESULT, matches_local_shell, validate_shell_owner_result
from wairu.sessions.shell_grants import (
    SHELL_GRANT_SOURCE,
    ShellGrantExpired,
    can_remember_shell_command,
    matching_shell_grant,
    remember_shell_grant,
    require_current_shell_grant,
    valid_shell_grant_proof,
)
from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS, matches_mutation_revision, mutation_target_path
from wairu.sessions.file_publication import PUBLICATION_FAILURES, PUBLICATION_OUTCOMES
from wairu.sessions.patch_undo import single_edit_undo_token
from wairu.sessions.batch_patch import PATCH_FILES, valid_patch_manifest, valid_patch_proof
from wairu.sessions.managed_jobs import START_MANAGED_JOB, valid_admission, valid_review
from wairu.sessions.process_jobs import (
    FOREGROUND_TOOL,
    MAX_JOB_WAIT_SECONDS,
    JOB_START_TOOLS,
    JOB_WAIT_TOOLS,
    COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES,
    FOREGROUND_SWARM_RESULT_SOURCES,
    GROUPED_COUNCIL_ARCHIVE_SOURCES,
    PAGED_SWARM_RESULT_SOURCES,
    START_CODE_INDEX,
    START_TERMINAL,
    STEER_SWARM,
    SWARM_JOB_START_TOOLS,
    TERMINAL_CONTROL_ADOPTED,
    recorded_job_id,
    terminal_control_proof,
    terminal_control_result,
    valid_job_wait_seconds,
)
from wairu.sessions.provider_tool_usage import read_tool_usage
from wairu.sessions.response_schema import OUTPUT_LIMIT_REASON, AnswerCheck, ResponseSchema
from wairu.sessions.session_plans import (
    CRITERIA_PLAN_TURN_VERSION,
    LOCAL_FILE_READS,
    PLAN_TURN_VERSIONS,
    require_plan_pin,
    valid_execution_pin,
    valid_pin,
)
from wairu.sessions.session_tasks import TASK_TURN_VERSION, valid_task_policy
from wairu.sessions.required_edits import (
    LAST_EDIT_BEFORE_VERIFIER,
    LAST_EDIT_GROUP_BEFORE_VERIFIER,
    LAST_EDIT_GROUP_LIMIT,
    LAST_EDIT_GROUP_REQUEST_LOCAL,
    LAST_EDIT_GROUP_RETRY,
    LAST_EDIT_REFRESH_BYTES,
    LAST_EDIT_SOURCE_BYTES,
    LAST_EDIT_WHOLE_FILE_READS,
    READ_EDIT_RECOVERY,
    READ_EDIT_REFRESHED,
    REQUIRED_EDIT_VERIFIER_VERSIONS,
    REQUIRED_EDIT_VERSION,
    checkpoint_edit_readiness,
    edit_reminder_paths,
    last_edit_group_source,
    last_edit_source,
    matches_read_edit_recovery_call,
    observe_verifier_edits,
    observes_verifier_edits,
    read_edit_recovery_target,
    refreshed_edit_reservation,
    required_edits_report,
    valid_edit_paths,
    valid_last_edit_group_limit,
    valid_last_edit_refresh_bytes,
    valid_last_edit_source_bytes,
    valid_required_edit_completion,
    valid_reserved_edit_refresh,
    validate_final_check_edits,
    validate_verifier_edit_observation,
    verifier_edit_plan,
)
from wairu.sessions.swarm_index import INDEX_READER, MOUNTED_SEARCH_PROOF
from wairu.sessions.swarm_source import REVIEW_FILE_READER
from wairu.sessions.swarm_job_notices import notice_tip, valid_notice_selection
from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT_MESSAGE, coding_swarm_batch_usage, swarm_effect, validate_swarm_scope
from wairu.sessions.private_council import admission_from_scope, council_effect
from wairu.sessions.swarm_routes import MemberRoute, split_worker_route
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT, artifact_directory, find_artifact, output_match_fields, read_artifact
from wairu.sessions.tool_outcomes import (
    shell_test_summary_policy,
    BRIEF_ENUM_ARGUMENT_REPAIR,
    CAPTURED_TEST_COUNTS_POLICIES,
    COMPACT_RANGE_FEEDBACK_POLICIES,
    COMPILER_ERROR_LOCATIONS_POLICIES,
    PYTEST_FAILURE_DETAILS_POLICIES,
    SOURCE_RANGE_OUTCOME_POLICIES,
    VERIFIER_ONLY_SHELL_POLICIES,
    DEFAULT_TOOL_ROUNDS, EMPTY_SYNTHESIS_NOTICE, FAILURE_STALL_REASONS, FINAL_SHELL_OFFLOAD_POLICY, FLAT_TOOL_REPAIR_POLICIES,
    FOREGROUND_OUTPUT_ARTIFACT_POLICIES, FOREGROUND_OUTPUT_LIMIT_POLICIES, STRUCTURED_OUTPUT_LIMIT_POLICIES,
    GUARDED_OUTPUT_LIMIT_POLICIES, HEADLESS_LOCAL_STALL_POLICY, HOST_TOOL_REJECTION,
    HOST_TOOL_VALIDATION_POLICIES, TOOL_DIAGNOSIS_POLICIES,
    LIVE_SUMMARY_SOURCE_HISTORY_POLICY, STAGED_SEARCH_HISTORY_POLICY, SUMMARY_SOURCE_HISTORY_POLICIES,
    WORKSPACE_SEARCH_HISTORY_POLICY, foreground_source_validation, source_history_validation_policy,
    TOOL_SCHEMA_BOUND_RULES, TOOL_SCHEMA_FIELD_POLICIES, TOOL_SCHEMA_POLICIES, TOOL_SCHEMA_STRING_RULES,
    FOREGROUND_TOOL_CUTOFF_RETRY_POLICY, OUTPUT_LIMIT_REDRAFT_POLICIES, OUTPUT_LIMIT_REDRAFT_POLICY,
    REQUIRED_CHECK_TOOL_CUTOFF_RETRY_POLICY, TOOL_CUTOFF_RETRY_POLICIES,
    CONTEXTUAL_READ_CYCLE_POLICIES, FAILURE_CYCLE_POLICIES, MIXED_TOOL_FAILURE_POLICIES, ORDERED_READ_CYCLE_POLICY,
    REPEATED_TOOL_FAILURE_POLICIES, REPEATED_TOOL_FAILURE_POLICY,
    PYTEST_TARGET_FAILURE_POLICY, RETAINED_PYTEST_COLLECTION_FAILURE_POLICY,
    TOOL_LIMIT_SYNTHESIS_POLICIES, TOOL_LIMIT_SYNTHESIS_POLICY, TOOL_MIXED_STALLED, TOOL_READ_CYCLE_STALLED, TOOL_READ_STALLED,
    TOOL_REJECTED, TOOL_STALLED, UNCHANGED_READ_TOOL_FAILURE_POLICY, local_read_round, repeated_local_reads,
    OPERATOR_DENIAL_SOURCE, PARTICIPANT_VETO_SOURCE, TOOL_SYNTHESIS_EMPTY, WORKER_OUTPUT_LIMIT_POLICIES, WORKER_SYNTHESIS_POLICIES,
    allow_tool_proposal_repair, compact_search_feedback, cycle_round, empty_tool_synthesis, failed_tool_round, final_redraft_prompt,
    max_output_tokens_from_config, mixed_failed_tool_round, normalize_denial_reason, output_limited_answer, shell_result_summary, stalled_tool_response,
    repeated_failure_cycle, successful_shell_feedback, tool_error_summary, tool_failure,
    valid_local_text_result, valid_tool_proposal_issue,
    worker_synthesis_signal,
)
from wairu.sessions.tool_routes import ToolRoute
from wairu.sessions.turn_pausing import PAUSE_FENCED, require_no_pause
from wairu.sessions.pool_input import (
    CAPPED_CODING_POOL_TURN_VERSION,
    DIRECT_INPUT_WINDOW_TURN_VERSION,
    DRAFT_VERIFIER_BLOCK_WORKER_TURN_VERSION,
    FOCUSED_EDIT_WORKER_TURN_VERSION,
    MARKERLESS_FINDINGS_WORKER_TURN_VERSION,
    MODEL_WINDOW_INPUT_LIMIT,
    READ_STALL_FINDINGS_WORKER_TURN_VERSION,
    VERIFIED_DRAFT_WORKER_VERSIONS,
    coding_opening_profile_version,
    coding_opening_version,
    coding_schema_profile_version,
    coding_wire_profile_version,
    local_input_proof,
    valid_pool_input_limit,
)
from wairu.sessions.turn_usage import valid_model_usage

CODING_RECEIPT_VERSION = 2
WORKER_RECHECKED_READS = frozenset({"list_dir", "glob", "grep", "read_file", "read_file_ranges", INDEX_READER, REVIEW_FILE_READER})
WORKER_REPEATABLE_READS = WORKER_RECHECKED_READS | {"read_file_lines"}
EDITOR_HANDOFF_VERSION = 1
EDITOR_HANDOFF_DIFF_LIMIT = 120 * 1024
SAVED_EDIT_DIFF_LIMIT = 120 * 1024
WORKSPACE_EDIT_PERMISSION = "workspace-edits"
_EDIT_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_EDITOR_HANDOFF_EVENTS = frozenset({"attempt.started", "effect.started", "tool.result", "turn.closed"})
INTERACTIVE_RECEIPT_VERSION = 3
HANDOFF_RECEIPT_VERSION = 4
INSTRUCTION_RECEIPT_VERSION = 5
FILE_INSTRUCTION_RECEIPT_VERSION = 6
COMPACTION_RECEIPT_VERSION = 7
REACTIVE_CONTEXT_RECEIPT_VERSION = 8
ROUTED_CONTEXT_RECEIPT_VERSION = 9
BUDGETED_CODING_RECEIPT_VERSION = 10
BUDGETED_INTERACTIVE_RECEIPT_VERSION = 11
POOLED_CODING_RECEIPT_VERSION = 12
POOLED_INTERACTIVE_RECEIPT_VERSION = 13
SWARM_INTERACTIVE_RECEIPT_VERSION = 14
HEADLESS_CONTEXT_TURN_VERSION = 24
HEADLESS_ROUTE_TURN_VERSION = 25
STRUCTURED_INTERACTIVE_TURN_VERSION = 26
HEADLESS_TASK_CONTEXT_TURN_VERSION = 33
HEADLESS_BOUNDED_CONTEXT_TURN_VERSION = 55
GUARDED_WORKER_CONTEXT_TURN_VERSION = 48
GUARDED_WORKER_FEEDBACK_TURN_VERSION = 49
GUARDED_WORKER_STEERING_TURN_VERSION = 50
GUARDED_WORKER_INHERITED_STEERING_TURN_VERSION = 51
GUARDED_WORKER_CAPPED_POOL_TURN_VERSION = 52
GUARDED_WORKER_WAKE_CONTEXT_TURN_VERSION = 56
GUARDED_WORKER_STEERING_VERSIONS = (
    GUARDED_WORKER_STEERING_TURN_VERSION, GUARDED_WORKER_INHERITED_STEERING_TURN_VERSION,
)
GUARDED_WORKER_CONTEXT_VERSIONS = (
    GUARDED_WORKER_CONTEXT_TURN_VERSION, GUARDED_WORKER_FEEDBACK_TURN_VERSION, *GUARDED_WORKER_STEERING_VERSIONS,
)


def guarded_worker_context_version(opening):
    version = coding_opening_profile_version(opening)
    if version == GUARDED_WORKER_CAPPED_POOL_TURN_VERSION:
        version = opening.get("guarded_worker_context_version")
    if version == GUARDED_WORKER_WAKE_CONTEXT_TURN_VERSION:
        return opening.get("guarded_wake_context_version")
    return version


_HEADLESS_CONTEXT_VERSIONS = (
    HEADLESS_CONTEXT_TURN_VERSION, HEADLESS_TASK_CONTEXT_TURN_VERSION, HEADLESS_BOUNDED_CONTEXT_TURN_VERSION,
)
# Older readers must refuse these profiles before resuming a turn with an output contract.
STRUCTURED_CODING_VERSIONS = {
    CODING_RECEIPT_VERSION: 15,
    BUDGETED_CODING_RECEIPT_VERSION: 16,
    POOLED_CODING_RECEIPT_VERSION: 17,
}
_HEADLESS_CODING_VERSIONS = (*STRUCTURED_CODING_VERSIONS, *STRUCTURED_CODING_VERSIONS.values())
RECORDED_PROJECT_BINDING = "stable-project-context-v2"
RECORDED_SQLITE_CONNECTION_BINDING = "stable-project-context-v3"
RECORDED_PROJECT_BINDINGS = (RECORDED_PROJECT_BINDING, RECORDED_SQLITE_CONNECTION_BINDING)
_POOLED_VERSIONS = (
    POOLED_CODING_RECEIPT_VERSION, POOLED_INTERACTIVE_RECEIPT_VERSION,
    STRUCTURED_CODING_VERSIONS[POOLED_CODING_RECEIPT_VERSION],
)
_BUDGETED_INTERACTIVE_VERSIONS = (BUDGETED_INTERACTIVE_RECEIPT_VERSION, POOLED_INTERACTIVE_RECEIPT_VERSION)
_BUDGETED_VERSIONS = (
    BUDGETED_CODING_RECEIPT_VERSION, POOLED_CODING_RECEIPT_VERSION, *_BUDGETED_INTERACTIVE_VERSIONS,
    STRUCTURED_CODING_VERSIONS[BUDGETED_CODING_RECEIPT_VERSION],
    STRUCTURED_CODING_VERSIONS[POOLED_CODING_RECEIPT_VERSION],
)
_REACTIVE_VERSIONS = (REACTIVE_CONTEXT_RECEIPT_VERSION, ROUTED_CONTEXT_RECEIPT_VERSION)
_COMPACTION_VERSIONS = (COMPACTION_RECEIPT_VERSION, *_REACTIVE_VERSIONS)
_INSTRUCTION_VERSIONS = (INSTRUCTION_RECEIPT_VERSION, FILE_INSTRUCTION_RECEIPT_VERSION)
_INTERACTIVE_VERSIONS = (
    INTERACTIVE_RECEIPT_VERSION, HANDOFF_RECEIPT_VERSION, *_INSTRUCTION_VERSIONS, *_COMPACTION_VERSIONS,
    *_BUDGETED_INTERACTIVE_VERSIONS,
)
_BUDGETED_INTERACTIVE_PROFILES = (
    INTERACTIVE_RECEIPT_VERSION, HANDOFF_RECEIPT_VERSION, FILE_INSTRUCTION_RECEIPT_VERSION,
    COMPACTION_RECEIPT_VERSION, REACTIVE_CONTEXT_RECEIPT_VERSION,
)
OUTPUT_READER_VERSION = 1
HANDOFF_OUTPUT_READER_VERSION = 2
SEARCH_OUTPUT_READER_VERSION = 3
HANDOFF_SEARCH_OUTPUT_READER_VERSION = 4
FLAT_SEARCH_OUTPUT_READER_VERSION = 5
_HANDOFF_OUTPUT_READERS = (HANDOFF_OUTPUT_READER_VERSION, HANDOFF_SEARCH_OUTPUT_READER_VERSION)
_SEARCH_OUTPUT_READERS = (SEARCH_OUTPUT_READER_VERSION, HANDOFF_SEARCH_OUTPUT_READER_VERSION, FLAT_SEARCH_OUTPUT_READER_VERSION)
_OUTPUT_READERS = (OUTPUT_READER_VERSION, HANDOFF_OUTPUT_READER_VERSION, *_SEARCH_OUTPUT_READERS)
OUTPUT_READER_TOOL = "read_tool_output"
SHELL_OUTPUT_EXCERPT_VERSION = 1
GRIMOIRE_SKILLDOC_PROFILE = 2


def _valid_handoff_pin(pin):
    return (
        isinstance(pin, dict) and set(pin) == {"sequence", "proposal"}
        and type(pin["sequence"]) is int and pin["sequence"] > 0
        and isinstance(pin["proposal"], str) and len(pin["proposal"]) == 64
        and all(char in "0123456789abcdef" for char in pin["proposal"])
    )


def _valid_identifier(value: object) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _valid_index_review(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"command_sha256", "arguments"}:
        return False
    args = value["arguments"]
    fields = {"target_path", "collection", "timeout_seconds"}
    return (
        _valid_digest(value["command_sha256"]) and isinstance(args, dict)
        and (set(args) == fields or (set(args) == fields | {"keyword_only"} and args["keyword_only"] is True))
        and isinstance(args["target_path"], str) and Path(args["target_path"]).is_absolute()
        and isinstance(args["collection"], str) and 1 <= len(args["collection"]) <= 63
        and type(args["timeout_seconds"]) is int and 1 <= args["timeout_seconds"] <= 86400
    )


class RejectedRollingCut(ValueError):
    """A proposed rolling cut failed the validation required by journal replay."""


class UnsettledTurn(ValueError):
    """An admitted operation has no conclusive receipt."""

    def __init__(self, state: str, detail: str, *, buffered_failure: dict | None = None,
                 replay_changes: tuple[str, ...] = ()) -> None:
        self.state = state
        self.buffered_failure = buffered_failure
        self.replay_changes = replay_changes
        super().__init__(detail)

    def diagnostic(self) -> dict:
        return {"state": self.state, "detail": str(self), **(self.buffered_failure or {}),
                **({"replay_changes": list(self.replay_changes)} if self.replay_changes else {})}


class ResponseReserveOverflow(UnsettledTurn):
    """The admitted output reserve alone consumes the local context window."""

    def __init__(self, state: str, reserve: int, window: int) -> None:
        super().__init__(state, f"The {reserve:,}-token response reserve leaves no input space in the "
                         f"{window:,}-token context window. Reduce the output cap or choose a larger window.")


class DialogueAdvanced(UnsettledTurn):
    def __init__(self) -> None:
        super().__init__("conversation_history_changed", "Conversation history advanced while preparing this prompt.")


class ProgramApprovalRequired(UnsettledTurn):
    """The headless coordinator parked at an exact native approval."""

    def __init__(self, workflow_id: str, step: str, digest: str, tool: str) -> None:
        self.approval = {"workflow_id": workflow_id, "step": step, "digest": digest, "tool": tool}
        super().__init__("program_approval_pending", f"Review the {tool} offer for {step} in workflow {workflow_id}")


async def saved_history(client, session_id, *, allow_empty=False, for_archive=False, settled_boundary=None) -> dict:
    from llmcore.exceptions import SessionNotFoundError

    try:
        session = await client.get_session(session_id)
        messages = session.messages
    except SessionNotFoundError as exc:
        if not allow_empty and settled_boundary is None:
            raise UnsettledTurn("history_unavailable", "The saved llmcore session is unavailable") from exc
        messages = []
    except Exception as exc:
        raise UnsettledTurn("history_unavailable", "Recorded turns require readable llmcore session history") from exc
    if not messages and not allow_empty and settled_boundary is None:
        raise UnsettledTurn("history_unavailable", "The saved llmcore session is empty")
    receipt = history_receipt(messages)
    if for_archive:
        receipt["archive_digest"] = history_receipt(messages, exclude_tokens=True)["digest"]
    if settled_boundary is not None:
        verify_settled_history(client, messages, settled_boundary, archive_digest=receipt.get("archive_digest"))
    return receipt


def verify_settled_history(client, messages, boundary, *, archive_digest=None):
    from wairu.sessions.coding_archive import storage_binding

    try:
        same_store = storage_binding(client) == boundary["storage"]
    except ValueError:
        same_store = False
    if not same_store:
        raise UnsettledTurn(
            "conversation_history_changed", "Reopen this conversation with its original llmcore session store.",
        )
    expected = boundary["count"]
    if len(messages) < expected:
        raise UnsettledTurn(
            "conversation_history_changed", "The saved model history is missing or shorter than the recorded conversation. "
            "Restore the model history or use /new to start a fresh conversation.",
        )
    digest = archive_digest if len(messages) == expected else None
    if digest is None:
        digest = history_receipt(messages[:expected], exclude_tokens=True)["digest"]
    if digest != boundary["digest"]:
        raise UnsettledTurn(
            "conversation_history_changed", "The saved model history differs from the recorded conversation. "
            "Restore the model history or use /new to start a fresh conversation.",
        )


def history_receipt(messages, *, exclude_tokens=False) -> dict:
    exclude = {"tokens"} if exclude_tokens else None
    return {
        "count": len(messages),
        "digest": contract_digest(
            {"messages": [message.model_dump(mode="json", exclude=exclude) for message in messages]}
        ),
    }


def request_fingerprint(request, runtime, options):
    active = options.get("active_history_handoff")
    reserves = options.get("context_reserves")
    route = options.get("route_options") or {}
    response_format = route.get("response_format")
    staged = options.get("required_staged_tool_result_projections") or ()
    call_ids = {message.id: message.tool_call_id for message in options.get("extra_messages") or ()} if staged else {}
    return contract_digest({
        "request": request, "runtime": runtime, "guidance": options.get("request_guidance"),
        "extras": [m.model_dump(mode="json", exclude={"id", "timestamp", "session_id", "tokens"})
                   for m in options.get("extra_messages") or ()],
        **({"require_inline_images": True} if options.get("require_inline_images") else {}),
        **({"require_guarded_context": True} if route.get("require_guarded_context") is True else {}),
        **({"context_reserves": reserves.to_record()} if reserves is not None else {}),
        **({"response_format": response_format} if response_format is not None else {}),
        **({"tool_choice": route["tool_choice"]} if route.get("tool_choice") is not None else {}),
        **({"disabled_tool_catalog_sha256": options["disabled_tool_catalog_sha256"]}
           if "disabled_tool_catalog_sha256" in options else {}),
        **({"active_history_handoff": [active.version, active.source_message_ids, active.source_digest, active.text]}
           if active is not None else {}),
        **({"tool_result_projections": [[item.message_id, item.source_digest, item.text] for item in projections]}
           if (projections := options.get("tool_result_projections")) else {}),
        **({"required_staged_tool_result_projections": [[call_ids[item.message_id], item.text] for item in staged]}
           if staged else {}),
    })


def valid_llmcore_bootstrap(value) -> bool:
    return isinstance(value, dict) and value.keys() == {"provider", "model"} and all(
        item is None or (isinstance(item, str) and 0 < len(item) <= 512
                         and item.isprintable() and not any(char.isspace() for char in item)
                         and "://" not in item)
        for item in value.values()
    )


def pending_interactive(journal, workspace, parent, *, include_darwin=False):
    try:
        with journal.transaction() as db:
            return pending_interactive_in(db, workspace, parent, include_darwin=include_darwin)
    except (FileNotFoundError, UninitializedJournal):
        return None


def require_idle_recorded_conversation(db, workspace, parent):
    pending = pending_interactive_in(db, workspace, parent, include_darwin=True)
    if pending:
        raise UnsettledTurn("active_turn", f"Resume the pending recorded turn {pending}. Use /recovery to inspect it.")


def require_current_dialogue(db, workspace, parent, lite_session, observed_cursor):
    from wairu.sessions.darwin_dialogue import dialogue_cursor_in

    if dialogue_cursor_in(db, workspace, parent, lite_session) != observed_cursor:
        raise DialogueAdvanced()


def _archive_binding(db, workspace, parent, current, *, fallback=False):
    rows = db.execute(
        """SELECT events.body FROM streams JOIN events ON events.stream=streams.id
           WHERE workspace=? AND parent=? AND category='coding' AND kind='turn.archived'
           ORDER BY events.rowid""",
        (workspace, parent),
    )
    binding = latest = None
    for row in rows:
        latest = json.loads(row["body"])
        if current in (latest["source_session"], latest["destination_session"]):
            binding = latest
            current = latest["destination_session"]
    return binding or (latest if fallback else None)


def archived_binding(journal, workspace, parent, current, *, fallback=False):
    try:
        with journal.transaction() as db:
            return _archive_binding(db, workspace, parent, current, fallback=fallback)
    except (FileNotFoundError, UninitializedJournal):
        return None


def local_edit(definition: Any) -> bool:
    """Check the concrete handler before trusting its single-file post-image."""
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin

    builtin = {"patch_file": FilesPlugin, "edit_file": FilesPlugin, "write_file": ShellPlugin}
    owner = builtin.get(getattr(definition, "name", None))
    handler = getattr(definition, "handler", None)
    return (
        owner is not None
        and type(getattr(handler, "__self__", None)) is owner
        and handler.__func__ is getattr(owner, definition.name)
        and getattr(definition, "execution_target", None) != "remote"
    )


def workspace_edit_review(turn, request) -> bool:
    """Check the recorded preview before granting a local workspace edit."""
    if (not turn.interactive or not turn.step_scoped or turn.stream_category != "coding"
            or turn.planning or turn.opened.get("editor_buffer_guard") or turn.opened.get("editor_edit_handoff")
            or "participant_guidance" in turn.opened):
        return False
    if request["tool"] == PATCH_FILES:
        files = request.get("files")
        if not valid_patch_manifest(files):
            return False
    elif request["tool"] in MUTATING_FILE_TOOLS and (file := request.get("file")):
        files = [file]
    else:
        return False
    for file in files:
        path = Path(file["path"])
        if not path.is_relative_to(turn.workspace):
            return False
        parts = path.relative_to(turn.workspace).parts
        if not parts or set(parts) & {"..", ".git", ".wairu"}:
            return False
        before, after = file["before"], file["after"]
        if (not isinstance(after, str) or not _EDIT_REVISION.fullmatch(after)
                or not isinstance(before, str) or (before != "absent" and not _EDIT_REVISION.fullmatch(before))):
            return False
    return True


def _reviewed_shell_command(turn, request) -> str | None:
    if (not turn.interactive or not turn.step_scoped or turn.stream_category != "coding"
            or turn.planning or request.get("tool") != "run_command" or request.get("file")
            or any(field in request for field in ("files", "managed_job", "index_job", "swarm_job", "swarm_message"))):
        return None
    call = turn._reviewed_call(request)
    if call is None or call["arguments"].keys() != {"command"}:
        return None
    command = call["arguments"]["command"]
    return command if can_remember_shell_command(command) else None


def _shell_grant_review(turn, request, grant) -> bool:
    return (_reviewed_shell_command(turn, request) is not None
            and valid_shell_grant_proof(grant, turn.workspace, turn.parent, request["arguments_sha256"]))


def reconcile_edit(
    call: dict[str, Any], definition: Any, proof: dict[str, Any] | None, *, publication=None,
    require_confirmed_publication: bool = False,
) -> dict[str, Any]:
    detail = f"Tool {call['name']} ({call['id']}) has no settled result"
    if not proof or not local_edit(definition):
        raise UnsettledTurn("outcome_unknown", detail)
    target = mutation_target_path(call["name"], call["arguments"], definition=definition)
    if target != proof["path"]:
        raise UnsettledTurn("outcome_unknown", detail + " and its authorized target changed")
    if proof.get("publication"):
        try:
            state = publication.inspect() if publication is not None else None
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise UnsettledTurn("outcome_unknown", detail + " and its publication evidence could not be checked") from exc
        if error := PUBLICATION_OUTCOMES.get(state):
            if require_confirmed_publication:
                raise UnsettledTurn("outcome_unknown", f"{detail}. {PUBLICATION_FAILURES[error]}")
            return {"call_id": call["id"], "tool_name": call["name"], "recovery": error,
                    **tool_failure(error, PUBLICATION_FAILURES[error])}
        matched = state == "confirmed"
    else:
        matched = matches_mutation_revision(Path(target), proof["after"])
    if not matched:
        raise UnsettledTurn("outcome_unknown", detail + " and its approved post-image is absent")
    observed = {"path": target, "revision": proof["after"], "recovery": "post_image_observed"}
    if call["name"] == "edit_file":
        observed["failed"] = proof["failed_edits"]
    return {
        "call_id": call["id"],
        "tool_name": call["name"],
        "success": True,
        "result": observed,
        "recovery": "post_image_observed",
    }


def editor_handoff_result(call_id, tool, request, offer, confirmed, *, conflict=False):
    result = {"call_id": call_id, "tool_name": tool, "success": confirmed}
    if conflict:
        return {**result, **tool_failure(
            "stale_target", "The editor reported a revision conflict. Re-read the affected files and propose a new edit",
        )}
    if not confirmed:
        return {**result, "result": None, "error": "The editor declined to acknowledge the reviewed edit"}
    if tool == PATCH_FILES:
        return {**result, "result": {"status": "applied", "handoff": "editor_acknowledged",
                                    "files": [{**file, "state": "after"} for file in offer["files"]]}}
    file = request["file"]
    payload = {"path": file["path"], "revision": file["after"], "handoff": "editor_acknowledged"}
    if tool == "edit_file":
        payload["failed"] = offer["failed_edits"]
    return {**result, "result": payload}


def valid_editor_patch_offer(offer, approval):
    return (isinstance(offer, dict) and set(offer) - {"versioned"} == {"request_id", "files"}
            and isinstance(approval, dict) and approval.get("approved") is True
            and isinstance(offer["request_id"], str) and offer["request_id"] == approval.get("request_id")
            and valid_patch_manifest(offer["files"]) and approval.get("files") == offer["files"]
            and ("versioned" not in offer or valid_editor_apply(offer["versioned"], offer["files"])))


def valid_single_editor_offer(offer, approval):
    file = approval.get("file") if isinstance(approval, dict) else None
    return (isinstance(offer, dict) and set(offer) - {"versioned"} == {"request_id", "failed_edits"}
            and type(offer["failed_edits"]) is int and offer["failed_edits"] >= 0
            and isinstance(offer["request_id"], str) and isinstance(file, dict)
            and approval.get("approved") is True and offer["request_id"] == approval.get("request_id")
            and isinstance(file.get("path"), str) and Path(file["path"]).is_absolute()
            and isinstance(file.get("after"), str) and file["after"].startswith("sha256:")
            and _valid_digest(file["after"][len("sha256:"):])
            and ("versioned" not in offer or valid_editor_apply(offer["versioned"], [file])))


def matches_editor_handoff_result(result, tool, request, offer):
    confirmed = result.get("success")
    if type(confirmed) is not bool:
        return False
    conflict = "versioned" in offer and not confirmed
    return result == editor_handoff_result(result["call_id"], tool, request, offer, confirmed, conflict=conflict)


PROVIDER_NO_SEND_SOURCES = ("capacity_queue", "spend_ledger", "buffered_unsent")


class SavedAnswerNeedsReview(RuntimeError):
    """Reopening the conversation would require more than settling a terminal reply."""


class CodingReceipts(JournalWriter):
    """Project the last model step and ordered tool receipts while holding a writer lease."""

    stream_category = "coding"

    def allows_patch_targets(self, files: list[dict]) -> bool:
        if self.stream_category != "coding":
            return False
        if selection := self.opened.get("participant_guidance"):
            paths = selection.get("patch_paths", ())
            return bool(files) and all(file["path"] in paths for file in files)
        if not self.opened.get("editor_buffer_guard"):
            return True
        return self.opened.get("editor_patch") in ("buffer", "handoff") and all(
            (path := Path(file["path"])).is_relative_to(self.workspace) and ".." not in path.parts for file in files
        )

    def __init__(
        self, journal: SessionJournal, workspace: str, stream: str | None = None, *, parent: str = "",
        on_receipt: Callable[[str, str, dict[str, Any], int], None] | None = None,
    ) -> None:
        super().__init__(journal, workspace, parent, self.stream_category, stream)
        self._on_receipt = on_receipt
        self.sealing_reply = False
        self.exit_after_reply = False
        self.saved_answer_only = False
        self._reset_projection()

    def _reset_projection(self) -> None:
        self.tail = 0
        self.paused: dict[str, Any] | None = None
        self.response_schema: ResponseSchema | None = None
        self.response_repair: dict[str, Any] | None = None
        self.findings_repairs: dict[int, dict] = {}
        self.check_reminder_step: int | None = None
        self.local_verifier_fallbacks: dict[int, dict[str, Any]] = {}
        self.edit_reminder_step: int | None = None
        self.read_edit_recovery: dict[str, Any] | None = None
        self.read_edit_refresh: dict[str, Any] | None = None
        self.checkpoints: dict[int, int] = {}
        self.before_completion: int | None = None
        self.required_edits_checkpoint: dict | None = None
        self.checkpoint_allocations: dict[int, dict[str, int]] = {}
        self.check_finish: dict[str, int] | None = None
        self.check_repair_needed: dict | None = None
        self.check_summary_inputs: list[dict] | None = None
        self.opened: dict[str, Any] = {}
        self.participant_steps: dict[int, list[dict]] = {}
        self.participant_source_steps: dict[int, dict] = {}
        self.headless_prompt: dict[str, Any] | None = None
        self.headless_prompt_sequence: int | None = None
        self.program_admission: dict[str, Any] | None = None
        self.steps: dict[int, dict[str, Any]] = {}
        self.settled_tool_catalogs: dict[int, str] = {}
        self.step_sequences: dict[int, int] = {}
        self._read_cycle_context: dict[int, tuple] = {}
        self.results: dict[str, dict[str, Any]] = {}
        self.result_sequences: dict[str, int] = {}
        self.approvals: dict[str, dict[str, Any]] = {}
        self.requests: dict[str, dict[str, Any]] = {}
        self.approval_sequences: dict[str, int] = {}
        self.questions: dict[str, dict[str, Any]] = {}
        self.question_resolutions: dict[str, dict[str, Any]] = {}
        self.blocked: dict[str, str] | None = None
        self.effects: dict[str, dict[str, Any]] = {}
        self.effect_sequences: dict[str, int] = {}
        self.tool_hooks: dict[tuple[str, str], dict[str, Any]] = {}
        self.inflight: int | None = None
        self.provider_attempt: dict[str, Any] | None = None
        self.provider_retries: dict[int, dict[str, Any]] = {}
        self.retry_transport_reviews: dict[int, int] = {}
        self.pending_provider_retry: dict[str, Any] | None = None
        self.lite_pool_input_refusals: dict[tuple[str, str], dict] = {}
        self.pool_cooldowns: dict[str, int] = {}
        self.reconciled_attempts: dict[int, dict[str, Any]] = {}
        self.initial_input: dict[str, Any] | None = None
        self.input_refusals: dict[int, int] = {}
        self.review_notice_cursor: int | None = None
        self.deferred_review_notices: set[int] = set()
        self.rejections: dict[int, int] = {}
        self.compact_feedback: dict[int, dict[str, str]] = {}
        self.compact_sequences: dict[int, int] = {}
        self.offloaded_feedback: dict[int, dict[str, Any]] = {}
        self.last_preflight: dict[str, Any] | None = None
        self.last_preflight_sequence: int | None = None
        self.tool_schema_recovery: dict[str, Any] | None = None
        self.session_hook: str | None = None
        self.tool_stall: dict[str, Any] | None = None
        self.closed: dict[str, Any] | None = None
        self.cancelled: dict[str, Any] | None = None
        self.steering_steps: dict[int, list[dict[str, str]]] = {}
        self.pool = None
        self.managed_budget_route: MemberRoute | None = None
        self.direct_budget_route: MemberRoute | None = None
        self.archive_request: dict[str, Any] | None = None
        self.archived: dict[str, Any] | None = None
        self.file_instruction_targets: dict[str, dict[str, Any]] = {}
        self.instruction_activations: dict[str, dict[str, Any]] = {}
        self.instruction_sequence: int | None = None
        self.context_pressure: dict[str, Any] | None = None
        self.context_rejections: dict[int, int] = {}
        self.last_context_rejection: dict[str, Any] | None = None
        self.context_retry: dict[str, Any] | None = None
        self.settled_retry_feedback: dict[int, dict[str, Any]] = {}
        self.context_retry_handoff: dict[str, Any] | None = None
        self.context_retry_active_handoff: dict[str, Any] | None = None
        self.context_retry_count = 0
        self.context_retry_stop: dict[str, Any] | None = None
        self.headless_context_binding: dict[str, Any] | None = None
        self.rolling_cut: dict[str, Any] | None = None
        self.rolling_skip: dict[str, Any] | None = None
        self.rolling_tokenizer_fallback: dict[str, Any] | None = None
        self.saved_command_refs: dict[str, int] = {}
        self.saved_text_pages: dict[str, dict[str, int]] = {}
        self.restored_saved_text_reads: dict[int, int] = {}

    def _lite_pool_refusal(self, body):
        current = self.provider_attempt or {}
        if (body.keys() != {"step", "attempt_sequence", "rejection"} or self.pool is None
                or self.inflight is None or self.inflight != body["step"]
                or current.get("sequence") != body["attempt_sequence"] or not current.get("replay_pin")
                or not (current.get("completion") or {}).get("spend")):
            raise ValueError("A Lite pool input refusal requires its original guarded request")
        proof = local_input_proof(body["rejection"], self.opened.get("pool_input_limit"))
        self.pool.offer({"provider": proof.provider, "instance": proof.instance, "model": proof.model})
        member = (proof.instance, proof.model)
        if member in self.lite_pool_input_refusals:
            raise ValueError("A Lite pool member already refused this request")
        return member

    def _pool_cooldown(self, body):
        current = self.provider_attempt or {}
        target = body.get("target")
        deadline = body.get("until_ms")
        if (
            body.keys() != {"attempt_sequence", "target", "destination", "until_ms"}
            or not self.pool_cooldown_recovery or self.pool is None or self.inflight is None
            or current.get("step") != self.inflight or current.get("sequence") != body["attempt_sequence"]
            or not (current.get("completion") or {}).get("spend")
            or not isinstance(target, str)
            or not isinstance(body["destination"], str)
            or self.pool.destination_bindings().get(target) != body["destination"]
            or type(deadline) is not int or not 0 < deadline <= MAX_POOL_COOLDOWN_MS
        ):
            raise ValueError("A guarded pool cooldown requires its original request and destination")
        return target, deadline

    def _validate_lite_pool_stop(self, body):
        refusal = next(reversed(self.lite_pool_input_refusals.values()), None)
        proof = refusal["rejection"] if refusal else {}
        required = counted_context_input(proof) or proof.get("input_tokens")
        if (refusal is None or type(body["pool_refusal_sequence"]) is not int
                or body["pool_refusal_sequence"] != refusal["sequence"]
                or body["step"] != refusal["step"]
                or body["required_input_tokens"] != required
                or body["available_input_tokens"] != refusal["rejection"]["input_limit"]):
            raise ValueError("The Lite pool stop differs from the last retained input refusal")

    def _validate_reactive_input_refusal(self, body):
        step = body.get("step")
        rejection = body["rejection"]
        limit = MODEL_WINDOW_INPUT_LIMIT if self.direct_input_window else self.opened.get("pool_input_limit")
        if (not limit or not self.reactive_context or type(step) is not int or step != self.inflight
                or type(body.get("attempt_sequence")) is not int
                or body["attempt_sequence"] != (self.provider_attempt or {}).get("sequence")
                or not _valid_digest(body.get("request"))
                or body.get("request_not_sent") is not True or "limits" in rejection):
            raise ValueError("Invalid recorded local input window refusal")
        if "preparation_source" in rejection and self.image_limits is not None:
            raise ValueError("A preparation retry cannot change a recorded native image policy")
        proof = local_input_proof(rejection, limit)
        if self.pool and (not self.context_retry or self.context_retry["step"] != step):
            retained = self.lite_pool_input_refusals.get((proof.instance, proof.model))
            if (retained is None or type(body.get("pool_refusal_sequence")) is not int
                    or body["pool_refusal_sequence"] != retained["sequence"] or retained["rejection"] != rejection):
                raise ValueError("The context retry did not bind a retained pool member refusal")
        elif "pool_refusal_sequence" in body:
            raise ValueError("The native refusal cannot cite an earlier pool walk")
        elif self.pool:
            self.require_context_retry_member(rejection, step)

    def _apply(self, kind: str, body: dict[str, Any], sequence: int) -> None:
        reviewed_decision = kind == "approval.decided" and self.opened.get("headless_review") and "request_id" in body
        if self.paused and kind in PAUSE_FENCED and not reviewed_decision:
            raise ValueError("A paused turn requires a continuation receipt")
        if kind in {"attempt.started", "effect.started", "turn.closed"} and (
            body.get("editor_buffer_guard") is not self.opened.get("editor_buffer_guard")
        ):
            raise ValueError("Recorded editor buffer guard changed")
        if kind in _EDITOR_HANDOFF_EVENTS:
            version = body.get("editor_edit_handoff")
            if version != self.opened.get("editor_edit_handoff") or (version is not None and type(version) is not int):
                raise ValueError("Recorded editor edit policy changed")
            if body.get("editor_patch") != self.opened.get("editor_patch"):
                raise ValueError("Recorded editor patch policy changed")
        if kind not in {"recovery.blocked", "archive.requested", "turn.archived"}:
            self.blocked = None
        if kind == "turn.opened":
            if self.stream_category != "swarm-turn" and body.get("version") == DRAFT_VERIFIER_BLOCK_WORKER_TURN_VERSION:
                raise ValueError("Unavailable verifier stops require a recorded Swarm writer")
            if self.stream_category != "swarm-turn" and body.get("version") == FOCUSED_EDIT_WORKER_TURN_VERSION:
                raise ValueError("Focused edit reminders require a recorded Swarm writer")
            if self.stream_category != "swarm-turn" and body.get("version") == MARKERLESS_FINDINGS_WORKER_TURN_VERSION:
                raise ValueError("Markerless findings require a recorded Swarm correction")
            if self.stream_category != "swarm-turn" and body.get("version") == READ_STALL_FINDINGS_WORKER_TURN_VERSION:
                raise ValueError("Read-stall findings require a recorded Swarm reviewer")
            if (self.stream_category != "swarm-turn"
                    and coding_wire_profile_version(body) in VERIFIED_DRAFT_WORKER_VERSIONS):
                raise ValueError("Verified draft completion is a Swarm worker profile")
            if "numbered_read_guidance" in body:
                from wairu.sessions.numbered_read_guidance import NUMBERED_READ_GUIDANCE_VERSIONS

                guide = body["numbered_read_guidance"]
                if (self.stream_category != "coding" or type(guide) is not int
                        or guide not in NUMBERED_READ_GUIDANCE_VERSIONS):
                    raise ValueError("Invalid recorded numbered read guidance")
            if "required_findings" in body:
                from wairu.sessions.turn_findings import finding_contract

                if (self.stream_category != "coding" or self.parent or body.get("parent_session")
                        or body.get("headless_prompt_version") not in HEADLESS_PROMPT_VERSIONS):
                    raise ValueError("Required findings need a recorded headless Lite turn")
                finding_contract(body["required_findings"])
            if "findings_join_numbered_fragments" in body and (
                body["findings_join_numbered_fragments"] is not True or "required_findings" not in body
                or not body["required_findings"].get("join_numbered_fragments", True)
            ):
                raise ValueError("Invalid findings source fragment policy")
            if "findings_repair_limit" in body and ("required_findings" not in body
                    or type(limit := body["findings_repair_limit"]) is not int or not 0 <= limit < 2**63):
                raise ValueError("Invalid required findings repair allowance")
            if "findings_repair_excerpt_bytes" in body:
                from wairu.sessions.turn_findings import valid_findings_excerpt_bytes

                if ("findings_repair_limit" not in body
                        or not valid_findings_excerpt_bytes(body["findings_repair_excerpt_bytes"])):
                    raise ValueError("Invalid required findings repair excerpt budget")
            if "findings_synthesis_excerpt_bytes" in body:
                from wairu.sessions.turn_findings import valid_findings_excerpt_bytes

                if (body.get("findings_join_numbered_fragments") is not True
                        or not valid_findings_excerpt_bytes(body["findings_synthesis_excerpt_bytes"])):
                    raise ValueError("Invalid required findings synthesis excerpt budget")
            if "observe_required_check_edits" in body and (
                body["observe_required_check_edits"] is not True or self.stream_category != "coding"
                or not body.get("required_check")
            ):
                raise ValueError("Native verifier observations require a recorded required check")
            if "focus_required_edit_after_repeated_reads" in body and (
                body["focus_required_edit_after_repeated_reads"] is not True or self.stream_category != "coding"
                or not body.get("required_edit_paths") or "plan_policy" in body
            ):
                raise ValueError("Read recovery requires a recorded coding turn with named edits")
            if LAST_EDIT_SOURCE_BYTES in body and (
                not valid_last_edit_source_bytes(body[LAST_EDIT_SOURCE_BYTES]) or self.stream_category != "coding"
                or not body.get("required_edit_paths") or {"plan_policy", "headless_repair_focus"} & body.keys()
                or coding_opening_version(body) not in RESERVED_CHECK_TURN_VERSIONS
                or type(limit := body.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS)) is not int or limit < 3
            ):
                raise ValueError("A final edit reservation needs named edits and a reserved verifier")
            if LAST_EDIT_GROUP_LIMIT in body and (
                LAST_EDIT_SOURCE_BYTES not in body or not valid_last_edit_group_limit(body[LAST_EDIT_GROUP_LIMIT])
                or body[LAST_EDIT_GROUP_LIMIT] == 1
            ):
                raise ValueError("A grouped final edit reservation needs an admitted source budget and group limit")
            if LAST_EDIT_GROUP_REQUEST_LOCAL in body and (
                body[LAST_EDIT_GROUP_REQUEST_LOCAL] is not True or LAST_EDIT_GROUP_LIMIT not in body
            ):
                raise ValueError("Request-local grouped source requires an admitted edit group")
            if LAST_EDIT_GROUP_RETRY in body and (
                body[LAST_EDIT_GROUP_RETRY] is not True or LAST_EDIT_GROUP_LIMIT not in body
            ):
                raise ValueError("Reserved edit group retry requires an admitted edit group")
            if LAST_EDIT_WHOLE_FILE_READS in body and (
                body[LAST_EDIT_WHOLE_FILE_READS] is not True or LAST_EDIT_SOURCE_BYTES not in body
            ):
                raise ValueError("Whole-file edit source requires an admitted final edit source budget")
            if LAST_EDIT_REFRESH_BYTES in body and (
                LAST_EDIT_SOURCE_BYTES not in body or not valid_last_edit_refresh_bytes(body[LAST_EDIT_REFRESH_BYTES])
                or not body[LAST_EDIT_REFRESH_BYTES]
            ):
                raise ValueError("A reserved source refresh needs an admitted scan byte budget")
            if "revisioned_file_reads" in body and (
                body["revisioned_file_reads"] is not True or self.stream_category != "coding" or coding_opening_version(body) == 1
                or {"plan_policy", "spec_workflow_scope", "participant_guidance", "editor_buffer_guard",
                    "editor_edit_handoff", "headless_repair_source"} & body.keys()
            ):
                raise ValueError("Revision-bearing plain reads require a recorded local editing turn")
            if "required_edit_version" in body and ("required_edit_paths" not in body
                    or type(body["required_edit_version"]) is not int
                    or body["required_edit_version"] not in (REQUIRED_EDIT_VERSION, *REQUIRED_EDIT_VERIFIER_VERSIONS)
                    or (body["required_edit_version"] in REQUIRED_EDIT_VERIFIER_VERSIONS and not body.get("required_check"))):
                raise ValueError("Invalid required edit policy version")
            if "required_edit_paths" in body and (
                self.stream_category != "coding" or not valid_edit_paths(body["required_edit_paths"])
                or type(limit := body.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS)) is not int or limit < 1
            ):
                raise ValueError("Invalid required edit paths")
            if "spec_workflow_scope" in body:
                from wairu.spec_scope import validate_spec_scope

                validate_spec_scope(body["spec_workflow_scope"], self.workspace, opening=body)
            if "participant_guidance" in body:
                from wairu.sessions.participant_guidance import validate_participant_guidance

                if (self.stream_category != "coding" or not body.get("parent_session")
                        or coding_opening_version(body) not in _INTERACTIVE_VERSIONS
                        or (self.parent and self.parent != body["parent_session"])
                        or {"spec_workflow_scope", "swarm_scope", "private_council_scope", "program_profile",
                            "task_policy", "required_check"} & body.keys()):
                    raise ValueError("Participant guidance requires a recorded Lite conversation turn.")
                validate_participant_guidance(
                    body["participant_guidance"], workspace=self.workspace, conversation=body["parent_session"],
                )
                if body["participant_guidance"].get("patch_paths") and any(body.get(key) for key in (
                    "editor_buffer_guard", "editor_edit_handoff", "editor_patch", "plan_policy",
                )):
                    raise ValueError("Reviewed participant patches require a direct workspace turn.")
            if "headless_local_stall" in body and (
                self.stream_category != "coding" or self.parent or body.get("parent_session") or "response_schema" in body
                or type(body["headless_local_stall"]) is not int or body["headless_local_stall"] != HEADLESS_LOCAL_STALL_POLICY
                or body.get("repeated_tool_failure") not in REPEATED_TOOL_FAILURE_POLICIES
            ):
                raise ValueError("Invalid headless tool stall policy")
            if "headless_retry_idle_once" in body and (
                body["headless_retry_idle_once"] is not True
                or self.stream_category != "coding" or self.parent or body.get("parent_session")
                or "budget_id" in body or "pool_name" in body or "swarm_scope" in body
            ):
                raise ValueError("Invalid headless stream-idle retry policy")
            if "coding_retry_unsent_once" in body and (
                body["coding_retry_unsent_once"] is not True or self.category != "coding"
                or body.get("version") == 1 or "budget_id" in body or "pool_name" in body
            ):
                raise ValueError("Invalid coding transport retry policy")
            if "recover_openai_stored_responses" in body:
                from wairu.sessions.stored_response import stored_response_worker

                if (body["recover_openai_stored_responses"] is not True
                        or (self.category != "coding" and not stored_response_worker(getattr(self, "worker", None)))
                        or body.get("version") == 1 or "budget_id" in body or "pool_name" in body):
                    raise ValueError("Invalid stored OpenAI response policy")
            if "tool_limit_synthesis" in body:
                policy = body["tool_limit_synthesis"]
                supported = WORKER_SYNTHESIS_POLICIES if self.stream_category == "swarm-turn" else (
                    TOOL_LIMIT_SYNTHESIS_POLICIES if self.stream_category == "coding" else ()
                )
                if type(policy) is not int or policy not in supported:
                    raise ValueError("Unsupported tool limit synthesis policy")
            if "repeated_tool_failure" in body and (
                type(body["repeated_tool_failure"]) is not int
                or body["repeated_tool_failure"] not in REPEATED_TOOL_FAILURE_POLICIES
            ):
                raise ValueError("Unsupported repeated tool failure policy")
            if "host_tool_validation" in body and (
                type(body["host_tool_validation"]) is not int
                or body["host_tool_validation"] not in HOST_TOOL_VALIDATION_POLICIES
            ):
                raise ValueError("Unsupported host tool validation policy")
            if self.stream_category == "coding" and {"native_argument_repair_hint", "native_argument_nested_repair_hint"} & body.keys():
                if (type(body.get("native_argument_repair_hint")) is not bool or "plan_policy" in body
                        or body.get("host_tool_validation") not in TOOL_SCHEMA_FIELD_POLICIES
                        or ("native_argument_nested_repair_hint" in body and (
                            body["native_argument_nested_repair_hint"] is not True or body["native_argument_repair_hint"] is not True
                        ))):
                    raise ValueError("Invalid foreground argument repair policy")
            if "native_patch_group_repair_hint" in body and (
                self.stream_category != "coding" or "plan_policy" in body
                or body.get("host_tool_validation") not in TOOL_SCHEMA_FIELD_POLICIES
                or body.get("native_argument_repair_hint") is not True
                or body["native_patch_group_repair_hint"] is not True
            ):
                raise ValueError("Invalid foreground patch group repair policy")
            if "native_patch_group_repair_scope" in body and (
                self.stream_category != "coding" or "plan_policy" in body
                or body.get("host_tool_validation") not in TOOL_SCHEMA_FIELD_POLICIES
                or body.get("native_argument_repair_hint") is not True
                or body["native_patch_group_repair_scope"] != "single-file"
            ):
                raise ValueError("Invalid foreground patch group repair scope")
            if "native_argument_enum_repair_hint" in body and (
                self.stream_category != "coding" or "plan_policy" in body
                or body.get("host_tool_validation") not in TOOL_SCHEMA_FIELD_POLICIES
                or body.get("native_argument_repair_hint") is not True
                or (body["native_argument_enum_repair_hint"] is not True and (
                    type(body["native_argument_enum_repair_hint"]) is not int
                    or body["native_argument_enum_repair_hint"] != BRIEF_ENUM_ARGUMENT_REPAIR
                ))
            ):
                raise ValueError("Invalid foreground enum repair policy")
            if "retry_argument_at_boundary" in body and (
                body["retry_argument_at_boundary"] is not True
                or self.stream_category not in ("coding", "swarm-turn")
                or (self.stream_category == "coding" and (
                    "plan_policy" in body or body.get("host_tool_validation") not in TOOL_SCHEMA_FIELD_POLICIES
                ))
            ):
                raise ValueError("Invalid last-round argument repair policy")
            if "saved_text_requires_selector" in body and (
                self.stream_category != "coding" or "plan_policy" in body
                or type(body["saved_text_requires_selector"]) is not bool
            ):
                raise ValueError("Invalid saved text catalog policy")
            if "compact_numbered_feedback" in body and (
                self.stream_category not in ("coding", "swarm-turn") or "plan_policy" in body
                or type(body["compact_numbered_feedback"]) is not bool
            ):
                raise ValueError("Invalid numbered feedback policy")
            if "revisioned_line_patches" in body and (
                self.stream_category != "coding" or coding_opening_version(body) == 1
                or body["revisioned_line_patches"] is not True
                or {"plan_policy", "editor_buffer_guard", "editor_patch", "editor_edit_handoff", "spec_workflow_scope",
                    "participant_guidance"} & body.keys()
            ):
                raise ValueError("Revision-pinned line patches require a direct recorded coding turn")
            version = coding_opening_version(body)
            profile_version = coding_opening_profile_version(body)
            if profile_version == DIRECT_INPUT_WINDOW_TURN_VERSION:
                if (self.category != "coding" or body.get("direct_input_window") is not True or "pool_name" in body
                        or ("headless_context_profile_version" not in body
                            and body.get("compaction", {}).get("reactive") is not True)):
                    raise ValueError("Invalid recorded native input window policy")
            elif {"direct_input_window", "direct_input_window_profile_version"} & body.keys():
                raise ValueError("Unsupported recorded native input window policy")
            if profile_version == CAPPED_CODING_POOL_TURN_VERSION:
                if (self.category != "coding" or not _valid_digest(body.get("pool_input_policy"))
                        or not valid_pool_input_limit(body.get("pool_input_limit"))
                        or not body.get("pool_name") or not body.get("budget_id")):
                    raise ValueError("Invalid capped coding pool opening")
            elif self.category == "coding" and any(
                key in body for key in ("pool_input_limit", "pool_input_policy", "coding_pool_profile_version")
            ):
                raise ValueError("Unsupported coding pool input cap")
            if self.category == "swarm-turn":
                version = guarded_worker_context_version(body)
            if profile_version == GUARDED_WORKER_CAPPED_POOL_TURN_VERSION and (
                version not in GUARDED_WORKER_CONTEXT_VERSIONS or not valid_pool_input_limit(body.get("pool_input_limit"))
                or body.get("guarded_worker_profile_version") != POOLED_CODING_RECEIPT_VERSION
                or not isinstance(pool_policy := body.get("pool_input_policy"), str)
                or not re.fullmatch("[a-f0-9]{64}", pool_policy)
            ):
                raise ValueError("Invalid guarded worker pool input cap")
            if version in GUARDED_WORKER_CONTEXT_VERSIONS:
                version = body.get("guarded_worker_profile_version")
                if (self.stream_category != "swarm-turn"
                        or version not in (BUDGETED_CODING_RECEIPT_VERSION, POOLED_CODING_RECEIPT_VERSION)):
                    raise ValueError("Mandatory opening context requires a guarded worker profile")
            elif "guarded_worker_profile_version" in body:
                raise ValueError("Unsupported guarded worker opening context")
            if "verifier_only_run_command" in body and (
                version not in RESERVED_CHECK_TURN_VERSIONS
                or body.get("host_tool_validation") not in VERIFIER_ONLY_SHELL_POLICIES
                or body["verifier_only_run_command"] is not True or not valid_check_command(body.get("required_check"))
            ):
                raise ValueError("Invalid verifier-only run_command policy")
            if "required_check_tail_lines" in body and (
                version not in CHECK_REMINDER_VERSIONS or not valid_check_tail_lines(body["required_check_tail_lines"])
            ):
                raise ValueError("Invalid recorded required-check output preview")
            if "required_check_timeout" in body and (
                version not in PINNED_TIMEOUT_CHECK_TURN_VERSIONS or not valid_check_timeout(body["required_check_timeout"])
            ):
                raise ValueError("Invalid recorded required-check timeout")
            if "supervise_required_check" in body:
                if body["supervise_required_check"] is not True or (
                    version not in (*HEADLESS_CHECK_TURN_VERSIONS, *INTERACTIVE_CHECK_TURN_VERSIONS)
                    or not valid_check_command(body.get("required_check"))
                ):
                    raise ValueError("Verifier supervision requires a recorded required check")
            if "keep_verifier_attached" in body and (
                body["keep_verifier_attached"] is not True or body.get("supervise_required_check") is not True
            ):
                raise ValueError("An attached verifier requires recorded supervision")
            for diagnostic in {"python_verifier_sites", "pytest_verifier_cases"} & body.keys():
                if (body[diagnostic] is not True or self.stream_category != "coding"
                        or version not in (*HEADLESS_CHECK_TURN_VERSIONS, *INTERACTIVE_CHECK_TURN_VERSIONS)
                        or not valid_check_command(body.get("required_check"))):
                    raise ValueError(f"{diagnostic} requires a recorded verifier")
            if "reserved_check_guidance" in body and (
                version not in RESERVED_CHECK_TURN_VERSIONS or body["reserved_check_guidance"] is not True
            ):
                raise ValueError("Invalid recorded reserved-check guidance")
            for policy in {"defer_rejection_check_until_edits", "defer_stall_check_until_edits",
                           "verify_when_required_edits_ready", "retain_failed_check_guidance"} & body.keys():
                if (version not in RESERVED_CHECK_TURN_VERSIONS or body[policy] is not True
                        or not body.get("required_edit_paths") or not valid_check_command(body.get("required_check"))):
                    raise ValueError(f"{policy} requires named edits and a reserved verifier")
            if "retain_failed_check_guidance" in body and body.get("verifier_only_run_command") is not True:
                raise ValueError("Retained verifier guidance requires a scoped shell")
            if {"required_check_evidence", "required_check_tail_lines", "required_check_timeout"} & body.keys() and (
                version not in (*HEADLESS_CHECK_TURN_VERSIONS, *INTERACTIVE_CHECK_TURN_VERSIONS)
                or not valid_required_check_evidence(body)
            ):
                raise ValueError(
                    f"Unsupported recorded required check evidence policy "
                    f"(version={version!r} evidence={body.get('required_check_evidence')!r} "
                    f"timeout={body.get('required_check_timeout')!r} tail={body.get('required_check_tail_lines')!r})"
                )
            limit = body.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS)
            if version in RESERVED_CHECK_TURN_VERSIONS:
                if type(limit) is not int or limit < 2 or body.get("tool_limit_synthesis") not in TOOL_LIMIT_SYNTHESIS_POLICIES:
                    raise ValueError("A reserved check requires ordinary tool rounds and final synthesis")
            if "headless_repair_source" in body:
                from wairu.sessions.headless_repair import read_repair_destination, valid_repair_source

                source = body["headless_repair_source"]
                if (self.stream_category != "coding" or self.parent or body.get("parent_session")
                        or "headless_route" not in body or "headless_tool_scope" not in body
                        or version not in RESERVED_CHECK_TURN_VERSIONS or not valid_repair_source(source)
                        or source["turn_id"] == self.id):
                    raise ValueError("A headless repair needs a distinct sealed verifier source and a scoped direct route")
                if "headless_repair_destination" in body:
                    destination = read_repair_destination(body["headless_repair_destination"])
                    if body["headless_route"].get("choice") != {
                        "provider": destination.instance, "model": destination.model, "effort": None,
                    }:
                        raise ValueError("The repair route differs from its recorded buffered destination")
            elif "headless_repair_destination" in body:
                raise ValueError("A buffered repair destination requires a failed verifier source")
            if "headless_repair_series" in body:
                from wairu.sessions.repair_series import valid_repair_series

                if ("headless_repair_source" not in body or not valid_repair_series(body["headless_repair_series"])
                        or body["headless_repair_series"]["root"] == self.id):
                    raise ValueError("A repair series requires a distinct failed verifier source and valid limits")
            if "headless_auto_repair" in body:
                from wairu.sessions.headless_repair import repairable_headless_opening
                from wairu.sessions.repair_series import valid_auto_repair

                if (self.stream_category != "coding" or self.parent or body.get("parent_session")
                        or "headless_repair_source" in body or not body.get("required_check")
                        or not repairable_headless_opening(body) or not valid_auto_repair(body["headless_auto_repair"])):
                    raise ValueError("Automatic repair requires a standalone Lite turn with a recorded verifier")
            if "headless_repair_additional_edits" in body and (
                "headless_repair_source" not in body or not valid_edit_paths(body["headless_repair_additional_edits"])
                or not set(body["headless_repair_additional_edits"]) <= set(body.get("required_edit_paths", ()))
            ):
                raise ValueError("Additional repair edits require a failed verifier and declared edit paths")
            if "headless_repair_compiler_sources" in body:
                from wairu.sessions.repair_callers import valid_caller_revisions
                from wairu.sessions.repair_compiler_context import COMPILER_REPAIR_READERS

                if ("headless_repair_source" not in body
                        or not valid_caller_revisions(body["headless_repair_compiler_sources"])
                        or not COMPILER_REPAIR_READERS <= set(body["headless_tool_scope"])):
                    raise ValueError("Compiler repair sources require a failed verifier and an admitted numbered reader")
            if "headless_repair_python_sources" in body:
                from wairu.sessions.repair_callers import valid_caller_revisions
                from wairu.sessions.repair_python_context import PYTHON_REPAIR_READERS

                if ("headless_repair_source" not in body
                        or not valid_caller_revisions(body["headless_repair_python_sources"])
                        or not PYTHON_REPAIR_READERS <= set(body["headless_tool_scope"])):
                    raise ValueError("Python repair sources require a failed verifier and an admitted numbered reader")
            if "headless_repair_saved_reads" in body:
                from wairu.sessions.repair_saved_reads import valid_repair_read_pins

                pins = body["headless_repair_saved_reads"]
                if ("headless_repair_source" not in body or not valid_repair_read_pins(pins)
                        or not {row["tool"] for row in pins} <= set(body["headless_tool_scope"])
                        or any(row["turn_id"] == self.id for row in pins)):
                    raise ValueError("Saved repair reads require admitted readers and recorded ancestor receipts")
            if "headless_repair_guidance" in body:
                from wairu.sessions.headless_repair import REPAIR_GUIDANCE_VERSION

                guidance = body["headless_repair_guidance"]
                if (type(guidance) is not int or guidance != REPAIR_GUIDANCE_VERSION
                        or "headless_repair_source" not in body or body.get("pin_task") is not True):
                    raise ValueError("Compact repair guidance requires a recorded repair and pinned task")
            if "repair_revisioned_reads" in body and (
                body["repair_revisioned_reads"] is not True or "headless_repair_source" not in body
                or "headless_repair_focus" in body or "read_file" not in body["headless_tool_scope"]
            ):
                raise ValueError("Revision-bearing plain repair reads require an admitted whole-file reader")
            if "headless_repair_focus" in body:
                from wairu.sessions.repair_focus import focus_tools, valid_repair_focus

                focus = body["headless_repair_focus"]
                if ("headless_repair_source" not in body or not valid_repair_focus(focus)
                        or not focus_tools(focus) <= set(body["headless_tool_scope"])
                        or ("caller_revisions" in focus and "grep" not in body["headless_tool_scope"])
                        or (focus.get("read_first") and limit < 3)
                        or focus["edit_result_at"] >= body["headless_repair_source"]["check_result_at"]):
                    raise ValueError("A focused repair requires a verified edit inside the recorded scope")
            if "headless_repair_progress" in body:
                from wairu.sessions.repair_progress import valid_repair_progress

                if "headless_repair_source" not in body or not valid_repair_progress(body["headless_repair_progress"]):
                    raise ValueError("Repair progress requires a recorded failed verifier and valid comparison policy")
            if "repair_verify_after_edit" in body and (
                body["repair_verify_after_edit"] is not True or "headless_repair_source" not in body
                or body.get("finish_after_check") is not True or body.get("verifier_only_run_command") is not True
                or body.get("check_after_rounds") != limit - 3 or limit < 4
                or {"checkpoints", "check_checkpoint_command"} & body.keys()
            ):
                raise ValueError("Post-edit repair verification needs room for the exact check and a correction")
            if "repair_edit_check_limit" in body:
                from wairu.sessions.headless_repair import repair_edit_check_limit

                repair_edit_check_limit(body)
                if body.get("repair_verify_after_edit") is not True:
                    raise ValueError("A repair check limit requires post-edit verification")
            if "repair_reserve_correction" in body and (
                body["repair_reserve_correction"] is not True or "headless_repair_focus" not in body
                or body.get("repair_verify_after_edit") is not True
            ):
                raise ValueError("A reserved correction requires focused post-edit verification")
            if "repair_correction_source_bytes" in body:
                from wairu.sessions.headless_repair import repair_correction_source_bytes

                repair_correction_source_bytes(body)
                if body.get("repair_reserve_correction") is not True:
                    raise ValueError("Correction source requires a reserved focused repair round")
            if "repair_retry_correction_proposal" in body and (
                body["repair_retry_correction_proposal"] is not True or body.get("repair_reserve_correction") is not True
            ):
                raise ValueError("A correction proposal retry requires a reserved focused repair round")
            if "local_verifier_fallback" in body and (
                self.stream_category != "coding" or version not in RESERVED_CHECK_TURN_VERSIONS
                or body["local_verifier_fallback"] is not True
            ):
                raise ValueError("A local verifier fallback requires a reserved coding check")
            if "check_after_rounds" in body or version in CHECKPOINT_TURN_VERSIONS:
                if (version not in (*CHECKPOINT_TURN_VERSIONS, *CHECK_FINISH_TURN_VERSIONS)
                        or not valid_check_after_rounds(body.get("check_after_rounds"), limit)):
                    raise ValueError("Invalid required-check checkpoint round")
            if "finish_after_check" in body or version in CHECK_FINISH_TURN_VERSIONS:
                if (version not in (*CHECK_FINISH_TURN_VERSIONS, *SMOKE_CHECK_TURN_VERSIONS, *CHECKPOINTS_TURN_VERSIONS)
                        or body.get("finish_after_check") is not True):
                    raise ValueError("Invalid recorded finish-after-check policy")
            if "check_checkpoint_command" in body or version in SMOKE_CHECK_TURN_VERSIONS:
                if (version not in SMOKE_CHECK_TURN_VERSIONS
                        or not valid_check_command(body.get("check_checkpoint_command"))
                        or body["check_checkpoint_command"] == body.get("required_check")):
                    raise ValueError("Invalid recorded smoke-check command")
            if "checkpoints" in body or version in CHECKPOINTS_TURN_VERSIONS:
                evidence_policy = base_check_evidence_policy(body)
                if (version not in CHECKPOINTS_TURN_VERSIONS
                        or not valid_checkpoints(body.get("checkpoints"), limit, body.get("required_check"),
                                                 required_edit_paths=body.get("required_edit_paths", ())
                                                 if "required_edit_version" in body else ())
                        or (version in READY_CHECKPOINTS_TURN_VERSIONS) != any(
                            READY_CHECKPOINT_FIELDS & row.keys() for row in body["checkpoints"]
                        ) or (any(row.get("independent") for row in body["checkpoints"])
                              != (evidence_policy == INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION))
                        or (evidence_policy != INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION
                            and (any(row.get("require_ready") for row in body["checkpoints"])
                                 != (evidence_policy == GATED_CHECKPOINT_EVIDENCE_VERSION)))
                        or (any({"ready_files", "ready_edits"} & row.keys() for row in body["checkpoints"])
                              and evidence_policy not in (
                                  FILE_READINESS_CHECK_EVIDENCE_VERSION, GATED_CHECKPOINT_EVIDENCE_VERSION,
                                  INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION,
                              ))):
                    raise ValueError("Invalid recorded verification checkpoints")
            if version in HEADLESS_CHECK_TURN_VERSIONS:
                version = body.get("required_check_profile_version")
                if (
                    self.stream_category != "coding" or self.parent or body.get("parent_session")
                    or version not in (*_HEADLESS_CODING_VERSIONS, HEADLESS_ROUTE_TURN_VERSION,
                                       *_HEADLESS_CONTEXT_VERSIONS, HEADLESS_PROGRAM_TURN_VERSION)
                    or not valid_check_command(body.get("required_check"))
                ):
                    raise ValueError("Invalid recorded headless check")
            elif version in INTERACTIVE_CHECK_TURN_VERSIONS:
                version = body.get("required_check_profile_version")
                if (
                    self.stream_category != "coding" or not body.get("parent_session") or "plan_policy" in body
                    or version not in (*_INTERACTIVE_VERSIONS, SWARM_INTERACTIVE_RECEIPT_VERSION, PROGRAM_TURN_VERSION,
                                       ACP_PROGRAM_TURN_VERSION, TASK_TURN_VERSION, STRUCTURED_INTERACTIVE_TURN_VERSION)
                    or not valid_check_command(body.get("required_check"))
                ):
                    raise ValueError("Invalid recorded interactive check")
            elif {"required_check", "required_check_profile_version"} & body.keys():
                raise ValueError("Unsupported recorded shell check")
            structured_interactive = version == STRUCTURED_INTERACTIVE_TURN_VERSION
            if structured_interactive:
                version = body.get("response_schema_profile_version")
                repair = body.get("response_repair_instruction")
                if (self.stream_category != "coding" or not body.get("parent_session")
                        or version not in (*_INTERACTIVE_VERSIONS, *PLAN_TURN_VERSIONS, TASK_TURN_VERSION,
                                           SWARM_INTERACTIVE_RECEIPT_VERSION, PROGRAM_TURN_VERSION, ACP_PROGRAM_TURN_VERSION)
                        or not isinstance(repair, str) or not repair.strip() or len(repair.encode()) > 65_536):
                    raise ValueError("Invalid interactive response schema profile")
            elif {"response_schema_profile_version", "response_repair_instruction"} & body.keys():
                raise ValueError("Unsupported interactive response schema profile")
            if version == HEADLESS_ROUTE_TURN_VERSION:
                from wairu.repl.startup_route import read_route_record

                version = body.get("headless_route_profile_version")
                if (
                    self.stream_category != "coding" or self.parent or body.get("parent_session")
                    or "pool_name" in body
                    or version not in (CODING_RECEIPT_VERSION, STRUCTURED_CODING_VERSIONS[CODING_RECEIPT_VERSION],
                                       BUDGETED_CODING_RECEIPT_VERSION,
                                       STRUCTURED_CODING_VERSIONS[BUDGETED_CODING_RECEIPT_VERSION],
                                       HEADLESS_PROGRAM_TURN_VERSION, *_HEADLESS_CONTEXT_VERSIONS)
                ):
                    raise ValueError("Invalid headless direct route profile")
                read_route_record(body.get("headless_route"))
            elif {"headless_route", "headless_route_profile_version"} & body.keys():
                raise ValueError("Unsupported headless direct route profile")
            if version == HEADLESS_BOUNDED_CONTEXT_TURN_VERSION:
                retry_limit = body.get("max_context_retries")
                if type(retry_limit) is not int or retry_limit < 2:
                    raise ValueError("Invalid recorded headless context retry limit")
            elif "max_context_retries" in body:
                raise ValueError("Unsupported recorded headless context retry limit")
            if version in _HEADLESS_CONTEXT_VERSIONS:
                version = body.get("headless_context_profile_version")
                keep = body.get("headless_context_keep_recent")
                if (
                    self.stream_category != "coding" or self.parent or body.get("parent_session")
                    or version not in (*_HEADLESS_CODING_VERSIONS, HEADLESS_PROGRAM_TURN_VERSION)
                    or body.get("llmcore_session_id") != f"headless-{self.id}" or type(keep) is not int or keep < 1
                ):
                    raise ValueError("Invalid headless context recovery profile")
            elif {"headless_context_profile_version", "headless_context_keep_recent"} & body.keys():
                raise ValueError("Unsupported headless context recovery profile")
            if version == TASK_TURN_VERSION:
                version = body.get("task_profile_version")
                if (self.stream_category != "coding" or not body.get("parent_session") or "plan_policy" in body
                    or not valid_task_policy(body.get("task_policy"))
                    or version not in (*_INTERACTIVE_VERSIONS, SWARM_INTERACTIVE_RECEIPT_VERSION,
                                       PROGRAM_TURN_VERSION, ACP_PROGRAM_TURN_VERSION)):
                    raise ValueError("Invalid recorded task profile")
            elif {"task_policy", "task_profile_version"} & body.keys():
                raise ValueError("Unsupported recorded task profile")
            if version in PLAN_TURN_VERSIONS:
                version = body.get("plan_profile_version")
                if (
                    self.stream_category != "coding" or not body.get("parent_session") or version not in _INTERACTIVE_VERSIONS
                    or not valid_pin(body.get("plan_policy"))
                    or {"program_profile", "program_profile_version", "swarm_scope", "swarm_profile"} & body.keys()
                ):
                    raise ValueError("Invalid recorded planning profile")
            elif {"plan_policy", "plan_profile_version"} & body.keys():
                raise ValueError("Unsupported recorded planning profile")
            if "accepted_plan" in body and (
                "plan_policy" in body or not valid_execution_pin(body["accepted_plan"])
                or self.stream_category != "coding" or not body.get("parent_session")
            ):
                raise ValueError("Invalid accepted plan binding")
            if version in (PROGRAM_TURN_VERSION, ACP_PROGRAM_TURN_VERSION):
                acp_program = version == ACP_PROGRAM_TURN_VERSION
                version = body.get("program_profile_version")
                if (
                    self.stream_category != "coding"
                    or version not in (*_INTERACTIVE_VERSIONS, SWARM_INTERACTIVE_RECEIPT_VERSION)
                    or (body.get("editor_buffer_guard") is True) != acp_program
                    or not valid_profile(body.get("program_profile"))
                ):
                    raise ValueError("Invalid recorded coding program profile")
            elif version == HEADLESS_PROGRAM_TURN_VERSION:
                version = body.get("program_profile_version")
                if (
                    self.stream_category != "coding" or self.parent
                    or version not in _HEADLESS_CODING_VERSIONS
                    or {"program_profile", "editor_buffer_guard", "editor_edit_handoff"} & body.keys()
                ):
                    raise ValueError("Invalid headless coding program profile")
            elif {"program_profile_version", "program_profile"} & body.keys():
                raise ValueError("Unsupported coding program profile")
            if version == SWARM_INTERACTIVE_RECEIPT_VERSION:
                version = body.get("swarm_profile")
                if version not in _INTERACTIVE_VERSIONS:
                    raise ValueError("Invalid recorded swarm parent profile")
                validate_swarm_scope(body.get("swarm_scope"), body.get("llmcore_session_id"))
            elif "swarm_scope" in body and "swarm_profile" not in body and version in _HEADLESS_CODING_VERSIONS:
                from wairu.sessions.swarm_parent import validate_headless_swarm_scope

                if (self.stream_category != "coding" or self.parent or body.get("parent_session")
                        or body.get("llmcore_session_id") != f"headless-{self.id}"):
                    raise ValueError("Invalid recorded headless swarm parent")
                validate_headless_swarm_scope(body["swarm_scope"], body.get("budget_id"), body.get("pool_name"))
            elif any(field in body for field in ("swarm_profile", "swarm_scope")):
                raise ValueError("Unsupported recorded swarm scope")
            if "private_council_scope" in body:
                scope = body["private_council_scope"]
                grant = admission_from_scope(scope)
                if version in _HEADLESS_CODING_VERSIONS:
                    valid_council = (not self.parent and not body.get("parent_session")
                                     and grant.session_id == body.get("llmcore_session_id") == f"headless-{self.id}"
                                     and not grant.automatic and "launch" in scope)
                else:
                    valid_council = (version in _INTERACTIVE_VERSIONS and grant.session_id == body.get("parent_session")
                                     and (not self.parent or self.parent == grant.session_id))
                if self.stream_category != "coding" or not valid_council:
                    raise ValueError("Invalid recorded private Council scope")
            if "private_council_deadline" in body:
                deadline = body["private_council_deadline"]
                if (version not in _HEADLESS_CODING_VERSIONS or "private_council_scope" not in body
                        or type(deadline) not in (float, int) or not math.isfinite(deadline) or deadline <= 0):
                    raise ValueError("Invalid recorded headless Lite Council deadline")
            if "frozen_council_preset" in body and (
                body["frozen_council_preset"] is not True or version not in _INTERACTIVE_VERSIONS
                or body.get("binding_policy") not in RECORDED_PROJECT_BINDINGS
                or "launch" not in body.get("private_council_scope", {})
            ):
                raise ValueError("A frozen Council preset requires an interactive turn with a saved Council launch")
            if version not in (
                1, CODING_RECEIPT_VERSION, *STRUCTURED_CODING_VERSIONS.values(),
                *_BUDGETED_VERSIONS, *_INTERACTIVE_VERSIONS,
            ):
                raise ValueError("Unsupported coding turn receipt version")
            if "headless_prompt_version" in body and (
                self.stream_category != "coding" or self.parent or body.get("parent_session")
                or version not in _HEADLESS_CODING_VERSIONS
                or type(body["headless_prompt_version"]) is not int
                or body["headless_prompt_version"] not in HEADLESS_PROMPT_VERSIONS
            ):
                raise ValueError("Invalid headless prompt profile")
            if body.get("headless_prompt_version") in HEADLESS_COMPACT_PROMPT_VERSIONS:
                if (body.get("llmcore_session_id") != f"headless-{self.id}"
                        or not valid_headless_compaction_policy(body.get("headless_compaction"), provider_tokenizer=True)):
                    raise ValueError("Invalid recorded headless compaction policy")
            elif "headless_compaction" in body:
                raise ValueError("Unsupported headless compaction profile")
            if "interactive_compaction" in body:
                policy, route = body["interactive_compaction"], body.get("options", {})
                if (self.stream_category != "coding" or not body.get("parent_session") or version not in _INTERACTIVE_VERSIONS
                        or not valid_headless_compaction_policy(policy, provider_tokenizer=True, interactive=True)
                        or ("tokenizer_destination" in policy and ("budget_id" in body or not isinstance(route, dict)
                            or route.get("manual_route") is not True or not route.get("provider") or not route.get("model")))):
                    raise ValueError("Invalid interactive rolling compaction policy")
            if "retire_recent_sources" in body and (
                type(body["retire_recent_sources"]) is not bool or self.stream_category != "coding" or version == 1
            ):
                raise ValueError("Invalid recent source retirement policy")
            if "recent_live_source_limits" in body:
                from wairu.sessions.summary_live_sources import valid_live_limits

                if body.get("retire_recent_sources") is not True or not valid_live_limits(body["recent_live_source_limits"]):
                    raise ValueError("Invalid live native source policy")
            if "live_rolling_source_history" in body and (
                body["live_rolling_source_history"] is not True or not body.get("recent_live_source_limits")
                or (body.get("interactive_compaction") or body.get("headless_compaction") or {}).get("retire_stale_sources") is not True
            ):
                raise ValueError("Invalid live rolling source policy")
            if "live_search_source_history" in body and (
                body["live_search_source_history"] is not True or not body.get("recent_live_source_limits")
                or body.get("staged_search_source_history") is not True
            ):
                raise ValueError("Invalid live workspace search policy")
            if "live_grep_source_history" in body and (
                body["live_grep_source_history"] is not True or not body.get("recent_live_source_limits")
            ):
                raise ValueError("Invalid live grep source policy")
            if "prior_live_source_turns" in body:
                from wairu.sessions.prior_live_sources import MAX_PRIOR_TURNS

                if (self.stream_category != "coding" or not body.get("parent_session")
                        or (self.parent and body["parent_session"] != self.parent)
                        or not body.get("recent_live_source_limits") or type(body["prior_live_source_turns"]) is not int
                        or not 1 <= body["prior_live_source_turns"] <= MAX_PRIOR_TURNS):
                    raise ValueError("Invalid prior native source policy")
            if "whole_file_source_history" in body and (
                body["whole_file_source_history"] is not True or self.stream_category != "coding" or version == 1
                or (body.get("retire_recent_sources") is not True and not (
                    body.get("interactive_compaction") or body.get("headless_compaction") or {}
                ).get("retire_stale_sources"))
            ):
                raise ValueError("Invalid whole-file source history policy")
            source_policy = source_history_validation_policy(body.get("host_tool_validation"))
            if "search_source_history" in body and (
                body["search_source_history"] is not True or self.stream_category != "coding" or version == 1
                or source_policy not in (
                    WORKSPACE_SEARCH_HISTORY_POLICY, STAGED_SEARCH_HISTORY_POLICY, *SUMMARY_SOURCE_HISTORY_POLICIES,
                )
                or (body.get("retire_recent_sources") is not True and not (
                    body.get("interactive_compaction") or body.get("headless_compaction") or {}
                ).get("retire_stale_sources"))
            ):
                raise ValueError("Invalid workspace search history policy")
            if ("staged_search_source_history" in body or source_policy == STAGED_SEARCH_HISTORY_POLICY) and (
                body.get("staged_search_source_history") is not True or body.get("search_source_history") is not True
                or source_policy not in (STAGED_SEARCH_HISTORY_POLICY, *SUMMARY_SOURCE_HISTORY_POLICIES)
            ):
                raise ValueError("Invalid staged workspace search policy")
            if ("summary_source_history" in body or source_policy in SUMMARY_SOURCE_HISTORY_POLICIES) and (
                body.get("summary_source_history") is not True or source_policy not in SUMMARY_SOURCE_HISTORY_POLICIES
                or self.stream_category != "coding" or not body.get("parent_session") or version not in _INTERACTIVE_VERSIONS
                or (not body.get("history_handoff") and (body.get("compaction") or {}).get("auto") != "model")
            ):
                raise ValueError("Invalid model summary source policy")
            if "summary_live_limits" in body or source_policy == LIVE_SUMMARY_SOURCE_HISTORY_POLICY:
                from wairu.sessions.summary_live_sources import valid_live_limits

                if (source_policy != LIVE_SUMMARY_SOURCE_HISTORY_POLICY
                        or not valid_live_limits(body.get("summary_live_limits"))):
                    raise ValueError("Invalid live model summary source policy")
            if structured_interactive or version in STRUCTURED_CODING_VERSIONS.values():
                self.response_schema = ResponseSchema.from_record(body.get("response_schema"))
            elif "response_schema" in body:
                raise ValueError("Unexpected recorded response schema")
            if "native_response_repair" in body and (
                body["native_response_repair"] is not True or self.response_schema is None
                or self.stream_category != "coding"
                or (not structured_interactive and (self.parent or body.get("parent_session")))
            ):
                raise ValueError("Invalid native response repair policy")
            if version in _BUDGETED_VERSIONS:
                if not _valid_identifier(body.get("budget_id")):
                    raise ValueError("Missing recorded workspace budget")
            elif "budget_id" in body:
                raise ValueError("Unsupported coding turn budget receipt version")
            if version in _POOLED_VERSIONS:
                if not isinstance(body.get("pool_name"), str) or not body["pool_name"].strip():
                    raise ValueError("Missing configured guarded pool")
            elif "pool_name" in body:
                raise ValueError("Unsupported guarded pool receipt version")
            if "headless_pool_scope" in body and (
                body["headless_pool_scope"] is not True or self.stream_category != "coding"
                or self.parent or body.get("parent_session") or version not in (
                    POOLED_CODING_RECEIPT_VERSION, STRUCTURED_CODING_VERSIONS[POOLED_CODING_RECEIPT_VERSION],
                )
            ):
                raise ValueError("Invalid recorded headless pool scope")
            if "pool_cooldown_recovery" in body and (
                body["pool_cooldown_recovery"] is not True or version != POOLED_INTERACTIVE_RECEIPT_VERSION
                or self.stream_category != "coding"
            ):
                raise ValueError("Invalid foreground pool cooldown policy")
            if version in _BUDGETED_INTERACTIVE_VERSIONS:
                profile = body.get("profile_version")
                if type(profile) is not int or profile not in _BUDGETED_INTERACTIVE_PROFILES:
                    raise ValueError("Invalid budgeted interactive profile")
                guarded_recovery = profile == REACTIVE_CONTEXT_RECEIPT_VERSION
                if guarded_recovery and any(
                    key in body.get("compaction", {}) for key in ("max_request_images", "max_encoded_image_bytes")
                ):
                    raise ValueError("Budgeted context recovery requires text input")
                if version == POOLED_INTERACTIVE_RECEIPT_VERSION:
                    from wairu.sessions.coding_pool import CodingPool

                    options = body.get("options")
                    if (
                        "budget_route" in body or not isinstance(options, dict)
                        or any(body.get(key) is not None or options.get(key) is not None for key in ("provider", "model"))
                    ):
                        raise ValueError("Invalid pooled interactive route")
                    self.pool = CodingPool.from_record(body["pool_name"], body.get("budget_pool"))
                    if (guarded_recovery or body.get("pool_input_limit") or body.get("pool_cooldown_recovery")) and not (
                        self.pool.destination_bindings()
                    ):
                        raise ValueError("Guarded pool recovery requires pinned destinations")
                else:
                    route = body.get("budget_route")
                    if not isinstance(route, dict):
                        raise ValueError("Invalid budgeted interactive route")
                    _, _, selected_effort = split_worker_route(route.get("grant"))
                    fields = {"grant", "provider", "instance"}
                    if (guarded_recovery or selected_effort is not None or (
                        "destination_revision" in route and body.get("host_tool_validation") in GUARDED_OUTPUT_LIMIT_POLICIES
                    )):
                        fields.add("destination_revision")
                    managed = isinstance(route, dict) and "openrouter_quote" in route
                    if managed:
                        fields.update(("destination_revision", "openrouter_quote"))
                    if (
                        "budget_pool" in body or set(route) != fields or not route["instance"]
                        or (managed and route["openrouter_quote"] is None)
                        or ("destination_revision" in fields and not route["destination_revision"])
                    ):
                        raise ValueError("Invalid budgeted interactive route")
                    admitted = MemberRoute(**route)
                    if admitted.grant.split("/", 1)[0] != admitted.instance:
                        raise ValueError("Invalid budgeted interactive route")
                    if managed:
                        self.managed_budget_route = admitted
                version = profile
            elif any(key in body for key in ("profile_version", "budget_route", "budget_pool")):
                raise ValueError("Unsupported budgeted interactive receipt")
            if "output_reader" in body:
                reader = body["output_reader"]
                if type(reader) is not int or reader not in _OUTPUT_READERS:
                    raise ValueError("Unsupported recorded tool output reader")
                if reader in _HANDOFF_OUTPUT_READERS and (
                    self.stream_category != "coding" or version not in _INTERACTIVE_VERSIONS
                    or not (body.get("history_handoff") or body.get("compaction"))
                ):
                    raise ValueError("Historical tool output requires an interactive handoff profile")
            if "compact_tool_annotations" in body:
                enabled = body["compact_tool_annotations"]
                interactive_setting = version in _INTERACTIVE_VERSIONS and enabled is False
                headless_setting = (
                    enabled is True and self.stream_category == "coding" and not self.parent
                    and "headless_route" in body and not {"parent_session", "budget_id", "pool_name"} & body.keys()
                )
                worker_setting = type(enabled) is bool and self.stream_category == "swarm-turn"
                if not (interactive_setting or headless_setting or worker_setting):
                    raise ValueError("Invalid recorded tool annotation setting")
            if "preserve_responses_tool_cache" in body and (
                body["preserve_responses_tool_cache"] is not True
                or self.category != "coding" or "headless_route" not in body
                or not body.get("required_check") or {"parent_session", "budget_id", "pool_name"} & body.keys()
            ):
                raise ValueError("Tool cache preservation requires a direct recorded headless verifier")
            if "shell_output_excerpt" in body and (
                self.stream_category != "coding" or version == 1 or "output_reader" not in body
                or type(body["shell_output_excerpt"]) is not int
                or body["shell_output_excerpt"] != SHELL_OUTPUT_EXCERPT_VERSION
            ):
                raise ValueError("Unsupported recorded shell output excerpt")
            if "mcp_output" in body and (
                self.stream_category != "coding" or version == 1
                or type(body["mcp_output"]) is not int or body["mcp_output"] != MCP_OUTPUT_VERSION
            ):
                raise ValueError("Unsupported recorded MCP output profile")
            if "headless_mcp" in body and (
                body["headless_mcp"] is not True
                or self.stream_category != "coding" or self.parent or body.get("parent_session")
            ):
                raise ValueError("Invalid recorded headless MCP profile")
            if "pin_task" in body and (
                body["pin_task"] is not True or self.stream_category != "coding" or version == 1
                or self.parent or body.get("parent_session")
            ):
                raise ValueError("Invalid recorded headless task pin")
            if "headless_steering" in body and (
                body["headless_steering"] is not True or self.stream_category != "coding"
                or version not in _HEADLESS_CODING_VERSIONS or self.parent or body.get("parent_session")
            ):
                raise ValueError("Invalid recorded headless steering profile")
            if "headless_cancellation" in body and (
                body["headless_cancellation"] is not True or self.stream_category != "coding"
                or version not in _HEADLESS_CODING_VERSIONS or self.parent or body.get("parent_session")
            ):
                raise ValueError("Invalid recorded headless cancellation profile")
            if "headless_pause" in body and (
                body["headless_pause"] is not True or body.get("headless_cancellation") is not True
            ):
                raise ValueError("Invalid recorded headless pause profile")
            if "headless_review" in body and (
                body["headless_review"] is not True or body.get("headless_pause") is not True
            ):
                raise ValueError("Invalid recorded headless tool review profile")
            if "headless_review_only" in body and (
                body.get("headless_review") is not True
                or not isinstance(body["headless_review_only"], list)
                or not body["headless_review_only"]
                or any(type(name) is not str or not name or name != name.strip()
                       for name in body["headless_review_only"])
                or len(set(body["headless_review_only"])) != len(body["headless_review_only"])
                or body["headless_review_only"] != sorted(body["headless_review_only"])
            ):
                raise ValueError("Invalid recorded headless review scope")
            if "headless_tool_scope" in body and (
                self.stream_category != "coding" or version not in _HEADLESS_CODING_VERSIONS
                or self.parent or body.get("parent_session")
                or not valid_tool_names(scope := body["headless_tool_scope"]) or not scope or scope != sorted(scope)
            ):
                raise ValueError("Invalid recorded headless tool scope")
            if "headless_approval_catalog" in body and (
                type(body["headless_approval_catalog"]) is not int
                or body["headless_approval_catalog"] != HEADLESS_APPROVAL_CATALOG_VERSION
                or self.stream_category != "coding" or version not in _HEADLESS_CODING_VERSIONS
                or self.parent or body.get("parent_session") or body.get("headless_review")
            ):
                raise ValueError("Invalid recorded headless approval catalog")
            if "headless_approval_policy" in body:
                policy = body["headless_approval_policy"]
                if (
                    self.stream_category != "coding" or version not in _HEADLESS_CODING_VERSIONS
                    or self.parent or body.get("parent_session")
                    or not isinstance(policy, dict) or set(policy) != {"permission_mode", "allowed_tools"}
                    or policy["permission_mode"] not in PERMISSION_MODES or not isinstance(policy["allowed_tools"], list)
                    or any(not isinstance(name, str) for name in policy["allowed_tools"])
                    or sorted(parse_allowed_tools(policy["allowed_tools"])) != policy["allowed_tools"]
                ):
                    raise ValueError("Invalid recorded headless approval policy")
            if "offload_shell_feedback" in body:
                offload = body["offload_shell_feedback"]
                if (
                    not (offload is True or type(offload) is int and offload == FINAL_SHELL_OFFLOAD_POLICY)
                    or self.stream_category != "coding" or version == 1 or "plan_policy" in body
                    or body.get("output_reader") not in _SEARCH_OUTPUT_READERS
                ):
                    raise ValueError("Invalid recorded shell feedback policy")
            if "offload_file_feedback" in body and (
                file_feedback_policy(body) is None
                or self.stream_category != "coding" or version == 1
                or "plan_policy" in body
            ):
                raise ValueError("Invalid recorded file feedback policy")
            if "local_skills" in body and (
                (body["local_skills"] is not True and (
                    type(body["local_skills"]) is not int or body["local_skills"] != GRIMOIRE_SKILLDOC_PROFILE
                ))
                or self.stream_category != "coding"
            ):
                raise ValueError("Invalid recorded local skill profile")
            schema_version = coding_schema_profile_version(body)
            worker_schema = schema_version == SWARM_TOOL_SCHEMA_TURN_VERSION
            if worker_schema:
                if self.stream_category != "swarm-turn" or "engine" in body.get("worker", {}):
                    raise ValueError("Swarm tool schema budgets require a recorded Lite worker")
                validate_worker_tool_schema({key: body[key] for key in TOOL_SCHEMA_FIELDS & body.keys()})
            if "tool_schema_budget" in body and not worker_schema and (
                self.stream_category != "coding" or version == 1 or "plan_policy" in body
                or type(body["tool_schema_budget"]) is not int or body["tool_schema_budget"] <= 0
            ):
                raise ValueError("Invalid recorded tool schema budget")
            if schema_version in (EAGER_TOOL_SCHEMA_TURN_VERSION, EXACT_TOOL_SEARCH_TURN_VERSION):
                if self.stream_category != "coding" or not body.get("tool_schema_budget"):
                    raise ValueError("Recorded tool discovery requires a coding turn with a schema budget")
                if schema_version == EAGER_TOOL_SCHEMA_TURN_VERSION or "tool_schema_eager" in body:
                    eager = body.get("tool_schema_eager")
                    if not valid_tool_names(eager) or eager != sorted(eager):
                        raise ValueError("Invalid recorded initial tool schema selection")
            elif not worker_schema and {"tool_schema_eager", "tool_schema_profile_version"} & body.keys():
                raise ValueError("Unsupported recorded initial tool schema selection")
            if schema_version == EXACT_TOOL_SEARCH_TURN_VERSION:
                if body.get("tool_search_exact_names") is not True:
                    raise ValueError("Invalid recorded exact tool discovery")
            elif not worker_schema and "tool_search_exact_names" in body:
                raise ValueError("Unsupported recorded exact tool discovery")
            if "swarm_result_reader" in body and (
                self.stream_category != "coding" or not body.get("parent_session")
                or "plan_policy" in body or body["swarm_result_reader"] is not True
            ):
                raise ValueError("Invalid recorded swarm result reader")
            if "default_swarm_reviews" in body and (
                body.get("swarm_result_reader") is not True or body["default_swarm_reviews"] is not True
            ):
                raise ValueError("Invalid recorded background review profile")
            if "swarm_result_sources" in body:
                sources = body["swarm_result_sources"]
                if body.get("swarm_result_reader") is not True or not (
                    sources is True or (type(sources) is int and sources in (
                        PAGED_SWARM_RESULT_SOURCES, COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES,
                        FOREGROUND_SWARM_RESULT_SOURCES, GROUPED_COUNCIL_ARCHIVE_SOURCES,
                    ))
                ):
                    raise ValueError("Invalid recorded swarm source reader")
            if "llmcore_bootstrap" in body and (
                self.stream_category != "coding"
                or (not body.get("parent_session") and not (body.get("headless_route") and body.get("budget_id")))
                or not valid_llmcore_bootstrap(body["llmcore_bootstrap"])
                or (not body.get("parent_session") and
                    body["llmcore_bootstrap"]["provider"] != body["headless_route"]["choice"]["provider"])
            ):
                raise ValueError("Invalid recorded provider bootstrap defaults")
            if "interactive_key_route" in body:
                key_route, options = body["interactive_key_route"], body.get("options", {})
                if (
                    self.stream_category != "coding" or not body.get("parent_session") or "budget_id" in body
                    or not isinstance(key_route, dict) or key_route.keys() != {"provider", "scope", "destination"}
                    or not isinstance(options, dict) or options.get("manual_route") is not True or not options.get("model")
                    or not isinstance(key_route["provider"], str) or not key_route["provider"]
                    or key_route["provider"] != options.get("provider") or key_route["provider"] != body.get("provider")
                    or options["model"] != body.get("model")
                    or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                           for digest in (key_route["scope"], key_route["destination"]))
                ):
                    raise ValueError("Invalid recorded interactive credential route")
            if "max_tool_rounds" in body and (
                self.stream_category != "coding" or version == 1
                or type(body["max_tool_rounds"]) is not int or body["max_tool_rounds"] < 0
            ):
                raise ValueError("Invalid recorded tool round limit")
            if "max_output_tokens" in body:
                if (self.stream_category not in {"coding", "swarm-turn"} or version == 1
                        or {"budget_id", "plan_policy", "pool_name"} & body.keys()):
                    raise ValueError("Invalid recorded output-token limit")
                max_output_tokens_from_config(body)
            if "reasoning_tokens" in body and (
                self.stream_category not in {"coding", "swarm-turn"} or "max_output_tokens" not in body
                or type(body["reasoning_tokens"]) is not int
                or not 0 < body["reasoning_tokens"] < body["max_output_tokens"]
                or "engine" in body.get("worker", {})
            ):
                raise ValueError("Invalid recorded Lite reasoning token limit")
            if "response_token_reserve" in body and (
                self.stream_category not in {"coding", "swarm-turn"} or "max_output_tokens" not in body
                or type(body["response_token_reserve"]) is not int
                or not body["max_output_tokens"] <= body["response_token_reserve"] < 2**53
            ):
                raise ValueError("Invalid recorded response-token reserve")
            worker_context = self.stream_category == "swarm-turn" and "compaction" in body
            if worker_context:
                from wairu.sessions.swarm_compaction import validate_worker_compaction_policy

                validate_worker_compaction_policy(body["compaction"])
            elif version in _COMPACTION_VERSIONS:
                from wairu.sessions.automatic_compaction import compaction_policy

                policy = body.get("compaction")
                if (
                    not isinstance(policy, dict) or compaction_policy(policy) != policy
                    or bool(policy.get("reactive")) != (version in _REACTIVE_VERSIONS)
                    or bool(policy.get("retry_target")) != (version == ROUTED_CONTEXT_RECEIPT_VERSION)
                    or ("opening_threshold_bytes" in policy
                        and (body.get("interactive_compaction") or {}).get("threshold_bytes")
                        != policy["opening_threshold_bytes"])
                ):
                    raise ValueError("Invalid recorded compaction policy")
            elif "compaction" in body:
                raise ValueError("Unsupported automatic compaction receipt version")
            if version == ROUTED_CONTEXT_RECEIPT_VERSION:
                if not isinstance(body.get("context_retry_target"), str) or "#" not in body["context_retry_target"]:
                    raise ValueError("Missing authorized context recovery target")
            elif "context_retry_target" in body:
                raise ValueError("Unsupported context recovery target receipt version")
            options = body.get("options")
            if isinstance(options, dict) and {"manual_route", "effort", "listed_effort"} & options.keys():
                from wairu.repl.route_picker import EFFORTS

                if (
                    self.stream_category != "coding" or version not in _INTERACTIVE_VERSIONS or "budget_id" in body
                    or options.get("manual_route") is not True
                    or any(not isinstance(body.get(key), str) or options.get(key) != body[key]
                           for key in ("provider", "model"))
                    or ("effort" in options and (options["effort"] not in EFFORTS or "context_retry_target" in body))
                    or ("listed_effort" in options and (
                        options["listed_effort"] is not True or "effort" not in options
                    ))
                ):
                    raise ValueError("Invalid recorded direct route and reasoning effort")
            if version == HANDOFF_RECEIPT_VERSION or (
                (version in (*_INSTRUCTION_VERSIONS, *_COMPACTION_VERSIONS) or worker_context) and "history_handoff" in body
            ):
                if not _valid_handoff_pin(body.get("history_handoff")):
                    raise ValueError("An admitted handoff requires a valid journal pointer")
            elif "history_handoff" in body:
                raise ValueError("Unsupported coding handoff receipt version")
            headless_instructions = (
                "workspace_instructions" in body and self.stream_category == "coding" and not self.parent
                and not body.get("parent_session") and version in _HEADLESS_CODING_VERSIONS
            )
            if headless_instructions or version in _INSTRUCTION_VERSIONS or (
                version in _COMPACTION_VERSIONS and "workspace_instructions" in body
            ):
                if "workspace_instructions" not in body:
                    raise ValueError("Missing recorded workspace instruction scope")
                snapshot = body["workspace_instructions"]
                if snapshot is not None and (
                    not isinstance(snapshot, dict) or snapshot.get("version") != 1
                    or not all(isinstance(snapshot.get(key), str) and snapshot[key] for key in ("root", "scope"))
                    or not isinstance(snapshot.get("text"), str)
                    or not isinstance(snapshot.get("sources"), list)
                ):
                    raise ValueError("Invalid recorded workspace instructions")
                if version != INSTRUCTION_RECEIPT_VERSION:
                    if snapshot is None or not isinstance(snapshot.get("scanned"), list):
                        raise ValueError("Missing workspace directory scope")
                    self.instruction_sequence = sequence
            elif "workspace_instructions" in body:
                raise ValueError("Unsupported workspace instruction receipt version")
            if "binding_policy" in body and (
                version not in _INTERACTIVE_VERSIONS or body["binding_policy"] not in RECORDED_PROJECT_BINDINGS
            ):
                raise ValueError("Invalid recorded project binding policy")
            if "managed_source_binding" in body and (
                version not in _INTERACTIVE_VERSIONS or not _valid_digest(body["managed_source_binding"])
            ):
                raise ValueError("Invalid recorded managed source binding")
            if "submission_id" in body and (version not in _INTERACTIVE_VERSIONS or not _valid_identifier(body["submission_id"])):
                raise ValueError("Invalid attached prompt ID")
            if "goal_round" in body:
                origin = body["goal_round"]
                if (version not in _INTERACTIVE_VERSIONS or not isinstance(origin, dict)
                        or set(origin) != {"goal_id", "ordinal"} or not _valid_identifier(origin["goal_id"])
                        or type(origin["ordinal"]) is not int or origin["ordinal"] < 1
                        or "submission_id" in body or "background_reply" in body):
                    raise ValueError("Invalid conversation goal round")
            if "output_limit_redraft" in body and (
                version not in (*_INTERACTIVE_VERSIONS, *_HEADLESS_CODING_VERSIONS)
                or type(body["output_limit_redraft"]) is not int
                or body["output_limit_redraft"] not in OUTPUT_LIMIT_REDRAFT_POLICIES
                or "plan_policy" in body or "response_schema" in body
                or (body["output_limit_redraft"] in TOOL_CUTOFF_RETRY_POLICIES and body.get("budget_id") is not None)
                or (body["output_limit_redraft"] == REQUIRED_CHECK_TOOL_CUTOFF_RETRY_POLICY
                    and not valid_check_command(body.get("required_check")))
            ):
                raise ValueError("Invalid output limit redraft policy")
            if "attached_steering" in body and (
                version not in _INTERACTIVE_VERSIONS or body["attached_steering"] is not True
            ):
                raise ValueError("Invalid attached steering profile")
            if "owner_steering" in body and (
                version not in _INTERACTIVE_VERSIONS or body["owner_steering"] is not True
            ):
                raise ValueError("Invalid owner steering profile")
            if "editor_buffer_guard" in body and (
                version not in _INTERACTIVE_VERSIONS or body["editor_buffer_guard"] is not True
            ):
                raise ValueError("Invalid recorded editor buffer guard")
            if "editor_reader" in body and (
                body.get("editor_buffer_guard") is not True or type(body["editor_reader"]) is not int
                or body["editor_reader"] != EDITOR_READER_VERSION
            ):
                raise ValueError("Invalid recorded editor reader profile")
            if "editor_edit_handoff" in body and (
                body.get("editor_buffer_guard") is not True
                or type(body["editor_edit_handoff"]) is not int or body["editor_edit_handoff"] != EDITOR_HANDOFF_VERSION
            ):
                raise ValueError("Invalid recorded editor handoff policy")
            if "editor_patch" in body and (
                body.get("editor_buffer_guard") is not True
                or body["editor_patch"] != ("handoff" if body.get("editor_edit_handoff") else "buffer")
            ):
                raise ValueError("Invalid recorded editor patch policy")
            if "headless_questions" in body:
                if (body["headless_questions"] is not True or body.get("headless_pause") is not True
                        or "interactive_questions" in body or type(body.get("question_version")) is not int
                        or body["question_version"] != 2):
                    raise ValueError("Invalid recorded headless question profile")
            elif {"interactive_questions", "question_version"} & body.keys() and (
                version not in _INTERACTIVE_VERSIONS or body.get("interactive_questions") is not True
                or ("question_version" in body and (
                    type(body["question_version"]) is not int or body["question_version"] not in (2, 3)
                ))
            ):
                raise ValueError("Invalid recorded question profile")
            if "background_reply" in body:
                provenance = body["background_reply"]
                if (
                    version not in _INTERACTIVE_VERSIONS or "submission_id" in body
                    or not isinstance(provenance, dict) or set(provenance) != {"origin", "question_id", "at", "command_id"}
                    or not _valid_identifier(provenance["origin"]) or not _valid_identifier(provenance["command_id"])
                    or not _valid_digest(provenance["question_id"])
                    or type(provenance["at"]) is not int or provenance["at"] < 1
                ):
                    raise ValueError("Invalid background answer provenance")
            if "memory_recall" in body:
                from wairu.sessions.memory_recall import validate_recorded_recall

                if version not in _INTERACTIVE_VERSIONS:
                    raise ValueError("Recorded memory recall requires an interactive turn")
                validate_recorded_recall(
                    body["memory_recall"],
                    query=body.get("display_prompt"), prompt=body.get("prompt"), system_prompt=body.get("system_prompt"),
                )
            if "prior_dialogue" in body:
                from wairu.sessions.darwin_dialogue import validate_dialogue

                if version not in _INTERACTIVE_VERSIONS or "background_reply" in body:
                    raise ValueError("Prior dialogue requires an interactive operator turn")
                validate_dialogue(body["prior_dialogue"], body["options"].get("request_guidance"))
            if "swarm_fork_dialogue" in body:
                from wairu.sessions.swarm_history import parent_fork_dialogue

                parent_fork_dialogue(body)
            if "dialogue_lookup" in body:
                from wairu.sessions.dialogue_lookup import DialogueLookupPolicy

                if (version not in _INTERACTIVE_VERSIONS or "background_reply" in body
                        or {"submission_id", "participant_guidance", "plan_policy", "spec_workflow_scope"} & body.keys()):
                    raise ValueError("Dialogue lookup requires a direct recorded operator turn.")
                DialogueLookupPolicy.from_record(body["dialogue_lookup"])
                if body["dialogue_lookup"]["lite_session"] != body["llmcore_session_id"]:
                    raise ValueError("The admitted dialogue lookup belongs to another native session.")
            self.opened = body
        elif kind == HEADLESS_PROMPT_EVENT:
            if (not self.opened.get("headless_prompt_version") or self.headless_prompt is not None
                    or self.provider_attempt or self.steps or self.closed or self.cancelled or self.archived or self.archive_request):
                raise ValueError("Unexpected headless prompt admission")
            validate_headless_prompt(
                body, version=self.opened["headless_prompt_version"], query=self.opened["prompt"],
                required_check=self.opened.get("required_check") is not None, structured=self.response_schema is not None,
                required_findings=self.opened.get("required_findings"),
            )
            self.headless_prompt = body
            self.headless_prompt_sequence = sequence
        elif kind == "program.admitted":
            if (
                not self.headless_program or self.program_admission is not None
                or self.steps or self.inflight is not None or self.closed
                or body.keys() != {"profile"} or (body["profile"] is not None and not valid_profile(body["profile"]))
            ):
                raise ValueError("Invalid headless program capability receipt")
            self.program_admission = body
        elif kind == "turn.pool_admitted":
            from wairu.sessions.coding_pool import CodingPool

            if not self.pool_name or self.pool is not None or self.provider_attempt or self.steps:
                raise ValueError("Unexpected guarded pool admission")
            self.pool = CodingPool.from_record(self.pool_name, body.get("pool"))
            if (self.headless_pool_scope or self.headless_context or self.opened.get("pool_input_limit")) and not (
                self.pool.destination_bindings()
            ):
                raise ValueError("The recorded pool requires pinned destinations")
        elif kind == "attempt.pool_input_refused":
            member = self._lite_pool_refusal(body)
            self.lite_pool_input_refusals[member] = {**body, "sequence": sequence}
        elif kind == "attempt.pool_cooldown":
            target, deadline = self._pool_cooldown(body)
            self.pool_cooldowns[target] = max(deadline, self.pool_cooldowns.get(target, 0))
        elif kind == "turn.managed_route_admitted":
            if (not self.budget_id or self.pool_name or self.interactive or self.headless_context or self.closed
                    or self.managed_budget_route or self.provider_attempt or self.steps or body.keys() != {"budget_route"}):
                raise ValueError("Unexpected managed coding route admission")
            record = body["budget_route"]
            if not isinstance(record, dict) or record.keys() != {
                "grant", "provider", "instance", "destination_revision", "openrouter_quote",
            }:
                raise ValueError("Invalid managed coding route admission")
            route = MemberRoute(**record)
            if route.openrouter_quote is None:
                raise ValueError("Missing managed coding quote")
            self._check_headless_budget_choice(route)
            self.managed_budget_route = route
        elif kind == "turn.direct_budget_route_admitted":
            if (self.stream_category != "coding" or not self.budget_id or self.pool_name or self.interactive
                    or self.headless_context or self.closed or not self.reports_output_limit
                    or self.direct_budget_route or self.managed_budget_route or self.provider_attempt
                    or self.steps or self.provider_retries or body.keys() != {"budget_route"}):
                raise ValueError("Unexpected direct coding route admission")
            record = body["budget_route"]
            if not isinstance(record, dict) or set(record) != {"grant", "provider", "instance", "destination_revision"}:
                raise ValueError("Invalid direct coding route admission")
            route = MemberRoute(**record)
            grant_instance, _, _ = split_worker_route(route.grant)
            if route.instance != grant_instance or not route.destination_revision:
                raise ValueError("Direct coding cutoff recovery requires a pinned native destination")
            self._check_headless_budget_choice(route)
            self.direct_budget_route = route
        elif kind == "context.headless_bound":
            needs_route = self.budget_id is not None and not self.pool_name
            fields = {"store", "config"} | ({"budget_route"} if needs_route else set())
            if (
                not self.headless_context or self.headless_context_binding is not None or self.provider_attempt
                or self.closed or set(body) != fields or not all(_valid_digest(body[k]) for k in ("store", "config"))
            ):
                raise ValueError("Invalid headless context binding")
            if needs_route:
                route = body["budget_route"]
                route_fields = {"grant", "provider", "instance", "destination_revision"}
                managed = isinstance(route, dict) and "openrouter_quote" in route
                if managed:
                    route_fields.add("openrouter_quote")
                if not isinstance(route, dict) or set(route) != route_fields or not route["destination_revision"]:
                    raise ValueError("Invalid headless context route")
                admitted = MemberRoute(**route)
                if managed:
                    if admitted.openrouter_quote is None:
                        raise ValueError("Missing managed coding quote")
                    self._check_headless_budget_choice(admitted)
                    self.managed_budget_route = admitted
            self.headless_context_binding = body
        elif kind == "response.repair_requested":
            step = body.get("step")
            previous = self.steps[max(self.steps)] if self.steps else {}
            if (
                not self.response_schema or self.response_repair or self.closed or self.inflight is not None
                or body.keys() - {"response_format"} != {"step", "reason"}
                or type(step) is not int or step != len(self.steps)
                or not previous or previous["calls"] or not previous.get("history")
                or body["reason"] is None or body["reason"] != self.check_structured_answer(previous).reason
            ):
                raise ValueError("Invalid recorded structured response repair")
            if "response_format" in body and (
                self.opened.get("native_response_repair") is not True
                or self.opened.get("pool_name") is not None or self.managed_budget_route is not None
                or self.opened.get("context_retry_target") is not None
                or not isinstance(body["response_format"], dict)
                or contract_digest({"format": body["response_format"]})
                != contract_digest({"format": self.response_schema.native_repair_format()})
            ):
                raise ValueError("The native response format differs from the recorded repair policy or schema")
            self.response_repair = body
        elif kind == "findings.repair_requested":
            step = body.get("step")
            previous = self.steps.get(max(self.steps, default=-1))
            if (body.keys() - {"accepted"} != {"step", "draft_sequence", "issues", "prompt"} or type(step) is not int
                    or previous is None or step != previous["step"] + 1 or previous["calls"]
                    or previous.get("tool_round_rejected") or not previous.get("history")
                    or type(body["draft_sequence"]) is not int or body["draft_sequence"] != self.step_sequences[step - 1]
                    or step in self.findings_repairs or len(self.findings_repairs) >= self.opened.get("findings_repair_limit", 0)
                    or self.inflight is not None or self.closed or self.cancelled or self.paused or self.archived
                    or not isinstance(body["prompt"], str) or not body["prompt"].strip()
                    or not isinstance(body.get("accepted", []), list)
                    or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in body.get("accepted", []))
                    or not isinstance(body["issues"], dict) or not body["issues"]
                    or any(type(count) is not int or count < 1 for count in body["issues"].values())):
                raise ValueError("Invalid recorded findings repair")
            self.findings_repairs[step] = {**body, "sequence": sequence}
        elif kind == "edit.reminder":
            step = body.get("step")
            previous = self.steps.get(max(self.steps, default=-1))
            if (type(step) is not int or self.edit_reminder_step is not None or self.inflight is not None
                    or self.closed or self.cancelled
                    or not previous or step != previous["step"] + 1 or not previous.get("history")
                    or not (missing := edit_reminder_paths(self, step, previous))
                    or body != {"step": step, "paths": missing}):
                raise ValueError("Invalid recorded required-edit reminder")
            self.edit_reminder_step = step
        elif kind == READ_EDIT_RECOVERY:
            target = self.read_edit_recovery_candidate(body.get("step"))
            if target is None or body != target:
                raise ValueError("Read recovery does not match the admitted policy and settled source receipts")
            self.read_edit_recovery = {**body, "sequence": sequence}
        elif kind == READ_EDIT_REFRESHED:
            if not valid_reserved_edit_refresh(self, body):
                raise ValueError("The source refresh does not match an unused final edit reservation")
            self.read_edit_refresh = {**body, "sequence": sequence}
        elif kind == "check.checkpoint":
            step = body.get("step")
            candidate = self.check_checkpoint_candidate(step, recorded=body)
            if candidate is None or body != candidate or (
                "ready_result_sequence" in body and type(body["ready_result_sequence"]) is not int
            ) or ("after_rounds" in body and type(body["after_rounds"]) is not int
            ) or ("independent" in body and body["independent"] is not True
            ) or ("before_completion" in body and body["before_completion"] is not True):
                raise ValueError("Invalid recorded required-check checkpoint")
            self.checkpoints[step] = sequence
            if body.get("before_completion") is True:
                # The opportunistic pre-completion check never consumes a
                # scheduled checkpoint deadline.
                self.before_completion = step
            elif body.get("after_required_edits") is True:
                self.required_edits_checkpoint = body
            else:
                self.checkpoint_allocations[body.get("after_rounds", step)] = body
        elif kind == "check.repair_needed":
            step = body.get("step")
            check = self.check_repair_candidate(step)
            if (check is None
                    or type(body.get("result_sequence")) is not int
                    or set(body) != {"step", "result_sequence", "inputs"}
                    or check["result_sequence"] != body["result_sequence"]):
                raise ValueError("A verifier repair needs the current passing result and an ordinary tool round")
            inputs = body["inputs"]
            if not isinstance(inputs, list) or validate_final_check_edits(self, check, inputs)["status"] != "superseded":
                raise ValueError("A verifier repair needs a changed approved edit")
            self.check_repair_needed = body
        elif kind == "check.finish":
            candidate = self.check_finish_candidate(body.get("step"))
            if (candidate is None or body != candidate or type(body.get("result_sequence")) is not int):
                raise ValueError("Verification synthesis requires its current passing shell result")
            self.check_finish = {**body, "sequence": sequence}
        elif kind == "check.reminder":
            step = body.get("step")
            previous = self.steps.get(max(self.steps, default=-1))
            after_calls = previous and previous["calls"]
            after_stall = check_follows_tool_stall(self, step)
            expected = {"step": step, **({"tool_stall_at": self.tool_stall["sequence"]} if after_stall else {})}
            reserved_after_calls = (
                after_calls and (after_stall or step == self.ordinary_tool_round_limit < self.tool_round_limit)
                and all(self.call_key(previous["step"], call["id"]) in self.results for call in after_calls)
            )
            if (
                coding_opening_version(self.opened) not in CHECK_REMINDER_VERSIONS or body != expected
                or self.check_reminder_step is not None or self.inflight is not None or self.closed
                or (self.tool_stall and (not after_stall or type(body.get("tool_stall_at")) is not int))
                or type(step) is not int or not 1 <= step < self.tool_round_limit
                or not previous or step != previous["step"] + 1 or (after_calls and not reserved_after_calls)
                or (previous.get("tool_round_rejected") and not check_follows_rejected_proposal(self, step))
                or not check_reminder_needed(self)
            ):
                raise ValueError("Invalid recorded required-check reminder")
            self.check_reminder_step = step
        elif kind == "check.local_fallback":
            step = body.get("step")
            candidate = self.local_verifier_candidate(step)
            if candidate is None or body != candidate or type(body.get("model_result_sequence")) is not int:
                raise ValueError("A local verifier needs its original settled verifier request")
            self.local_verifier_fallbacks[step] = {**body, "sequence": sequence}
            self.steps[step] = {**self.steps[step], "calls": [body["call"]]}
            self.step_sequences[step] = sequence
        elif kind == "attempt.started":
            refresh_sequence = body.get("read_edit_refresh_sequence")
            if ((refresh_sequence is not None and type(refresh_sequence) is not int)
                    or refresh_sequence != self.read_edit_refresh_sequence(body["step"])):
                raise ValueError("The model request changed its reserved edit source refresh")
            if "findings_guidance_bytes" in body:
                from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

                size = body["findings_guidance_bytes"]
                if type(size) is not int or not 0 < size <= MAX_GUIDANCE_BYTES or not body.get("step"):
                    raise ValueError("Invalid joined source guidance size")
            repair_sequence = body.get("findings_repair_sequence")
            expected_repair = self.findings_repairs.get(body["step"], {}).get("sequence")
            if (repair_sequence is not None and type(repair_sequence) is not int) or repair_sequence != expected_repair:
                raise ValueError("The attempt changed its findings repair binding")
            if body.get("tool_schema_sequence") != (self.tool_schema_recovery or {}).get("sequence"):
                raise ValueError("The model request changed its tool schema recovery binding")
            if self.check_checkpoint_candidate(body["step"]) is not None:
                raise ValueError("The model request requires its early verification checkpoint")
            if self.check_finish_candidate(body["step"]) is not None:
                raise ValueError("The model request requires its verified synthesis boundary")
            if self.opened.get("headless_prompt_version") and self.headless_prompt_sequence is None:
                raise ValueError("The model request requires its saved headless prompt")
            prompt_cursor = body.get("headless_prompt_sequence")
            if (prompt_cursor is not None and type(prompt_cursor) is not int) or prompt_cursor != self.headless_prompt_sequence:
                raise ValueError("The model request changed its headless prompt binding")
            if self.headless_program and self.program_admission is None:
                raise ValueError("The headless program capability has no admission receipt")
            if self.headless_context and (not self.headless_context_binding or not body.get("completion")):
                raise ValueError("Headless context recovery requires a pinned native completion")
            if self.opened.get("headless_compaction") and (
                not body.get("completion") or body.get("pressure_sequence") != (self.rolling_cut or {}).get("sequence")
            ):
                raise ValueError("The headless model request did not bind its compaction state and saved input")
            if self.opened.get("interactive_compaction") and (
                not body.get("completion")
                or body.get("pressure_sequence") != self.pressure_sequence(body["step"])
                or body.get("rolling_cut_sequence") != (self.interactive_cut(body["step"], apply_retry=True) or {}).get("sequence")
            ):
                raise ValueError("The interactive model request did not bind its rolling decision and saved input")
            if "rolling_cut_sequence" in body and (not self.opened.get("interactive_compaction")
                                                   or type(body["rolling_cut_sequence"]) is not int):
                raise ValueError("Unexpected active history cut binding")
            self._check_question_boundary(body)
            packet = body.get("review_notices")
            step = body["step"]
            previous = self.provider_attempt or {}
            if "check_summary_inputs" in body:
                inputs = body["check_summary_inputs"]
                check = self.summary_verifier(step)
                if (not check or not isinstance(inputs, list)
                        or validate_final_check_edits(self, check, inputs)["status"] != "superseded"):
                    raise ValueError("Summary drift requires a superseded verifier at the closing request")
            if previous.get("step") == step and previous.get("check_summary_inputs") != body.get("check_summary_inputs"):
                raise ValueError("A retry changed the closing request's verifier observations")
            if "review_notices" in body and (not self.interactive or self.planning or not valid_notice_selection(packet)):
                raise ValueError("Invalid background reviewer notice selection")
            if previous.get("step") == step:
                expected = previous.get("review_notices")
                if expected and step in self.deferred_review_notices:
                    expected = {"after": expected["after"], "records": []}
                if packet != expected:
                    raise ValueError("A replay changed the bound reviewer notices")
            if self.steering_enabled:
                from wairu.sessions.turn_steering import (MAX_STEERS_PER_TURN, valid_steering_command_id, validate_steer_text)

                step, steering = body["step"], body.get("steering")
                if (
                    not isinstance(steering, list) or len(steering) > MAX_STEERS_PER_TURN
                    or any(not isinstance(item, dict) or set(item) != {"command_id", "text"}
                           or not valid_steering_command_id(item["command_id"]) for item in steering)
                    or len({item["command_id"] for item in steering}) != len(steering)
                    or (step in self.steering_steps and self.steering_steps[step] != steering)
                ):
                    raise ValueError("Invalid recorded steering selection")
                for item in steering:
                    validate_steer_text(item["text"])
                self.steering_steps[step] = steering
            elif "steering" in body:
                raise ValueError("Steering is unavailable for this turn profile")
            advice = self.opened.get("participant_guidance", {})
            if limits := advice.get("live"):
                from wairu.sessions.participant_guidance import (
                    render_participant_guidance,
                    validate_reply_inputs,
                    validate_source_packets,
                )

                current = body.get("participant_input")
                if not isinstance(current, list):
                    raise ValueError("Invalid recorded participant reply selection")
                new_sources = body.get("participant_sources", {})
                if "participant_sources" in body:
                    if not limits.get("with_sources"):
                        raise ValueError("Participant sources are unavailable for this live turn")
                    validate_source_packets(new_sources, conversation=self.opened["parent_session"])
                if step in self.participant_steps and (
                    current != self.participant_steps[step] or new_sources != self.participant_source_steps.get(step, {})
                ):
                    raise ValueError("A replay changed its recorded participant input")
                sources = self.participant_sources_before(step)
                if sources.keys() & new_sources.keys():
                    raise ValueError("A participant source packet was already admitted")
                sources.update(new_sources)
                messages = [item for number, rows in self.participant_steps.items() if number < step for item in rows]
                messages.extend(current)
                validate_reply_inputs(messages, sources=sources)
                if len(messages) > limits["max_replies"] or (
                    (messages or advice.get("patch_paths")) and len(render_participant_guidance({
                        **advice, "replies": messages, "sources": sources,
                    }).encode()) > limits["max_bytes"]
                ):
                    raise ValueError("Recorded participant input exceeds the admitted limit")
                self.participant_steps[step] = current
                if new_sources:
                    self.participant_source_steps[step] = new_sources
            elif "participant_input" in body or "participant_sources" in body:
                raise ValueError("Live participant input is unavailable for this turn")
            if self.pool_name and self.pool is None:
                raise ValueError("The guarded pool must be admitted before dispatch")
            retry = self.pending_provider_retry
            if retry and (
                body["step"] != retry["step"] or body.get("replay_pin") != retry["replay_pin"]
                or body.get("owner_retry_sequence") != retry["sequence"]
            ):
                raise ValueError("The model step did not bind the authorized retry")
            if not retry and "owner_retry_sequence" in body:
                raise ValueError("Missing provider retry authorization")
            if (body.get("http_read_timeout") != (retry or {}).get("http_read_timeout")
                    or ("http_read_timeout" in body and not self._supports_retry_timeout(body["http_read_timeout"]))):
                raise ValueError("The provider retry did not bind its authorized read timeout")
            initial = body.get("initial_input")
            if initial is not None:
                if (
                    body["step"] != 0 or not self.step_scoped or not body.get("replay_pin")
                    or not isinstance(initial, dict) or set(initial) != {"session", "store", "send_system"}
                    or not isinstance(initial["session"], dict) or not isinstance(initial["store"], str)
                    or type(initial["send_system"]) is not bool
                    or (self.initial_input is not None and initial != self.initial_input)
                ):
                    raise ValueError("Invalid initial model input pin")
                self.initial_input = initial
            elif body["step"] == 0 and self.initial_input is not None:
                raise ValueError("Missing recorded initial model input")
            if "completion" in body:
                completion = body["completion"]
                if (
                    not self.step_scoped or body["step"] != len(self.steps) or not isinstance(completion, dict)
                    or set(completion) - {"stream", "tool_stream", "spend"} != {"key", "session", "store", "runtime"}
                    or ("stream" in completion and completion["stream"] is not True)
                    or ("tool_stream" in completion and (
                        completion["tool_stream"] is not True or completion.get("stream") is not True
                    ))
                    or not all(isinstance(completion[k], str) and completion[k] for k in ("key", "store", "runtime"))
                    or not isinstance(completion["session"], dict)
                    or ("spend" in completion) != bool(self.budget_id)
                    or (self.budget_id and (
                        completion.get("spend") is not True or completion.get("tool_stream") is not True
                        or not _valid_identifier(completion["key"])
                    ))
                    or (body["step"] == 0 and (
                        not initial or any(completion[k] != initial[k] for k in ("session", "store"))
                    ))
                ):
                    raise ValueError("Invalid saved completion binding")
            elif self.budget_id:
                raise ValueError("Budgeted coding requires a pinned stream completion")
            if self.stream_category == "coding" and "accept_truncated_tool_stream" in body and (
                body["accept_truncated_tool_stream"] is not True or not self.guarded_tool_cutoff_scope
                or not (body.get("completion") or {}).get("tool_stream")
            ):
                raise ValueError("Budgeted tool cutoff recovery requires a pinned foreground stream")
            if "capacity_queue" in body:
                from wairu.sessions.live_native_sources import (
                    WORKTREE_RETRY_SOURCES,
                    pins_worktree_retry_sources,
                )

                guarded_worktree = bool(self.budget_id and body.get(WORKTREE_RETRY_SOURCES)
                                        and pins_worktree_retry_sources(self))
                if (body["capacity_queue"] is not True or self.category not in {"coding", "swarm-turn"}
                        or (self.budget_id and not guarded_worktree)
                        or not body.get("completion") or not body.get("replay_pin")):
                    raise ValueError("Capacity recovery requires a pinned Lite request with the admitted dispatch policy")
            if "buffered_retry_route" in body:
                route = self.buffered_unsent_route(body)
                completion = body.get("completion") or {}
                if (self.category != "coding" or self.opened.get("coding_retry_unsent_once") is not True
                        or not body.get("replay_pin") or not route or not route.destination_revision
                        or route.openrouter_quote or not completion
                        or any(completion.get(key) for key in ("stream", "tool_stream", "spend"))):
                    raise ValueError("Invalid saved buffered retry destination")
            if (retry and body.get("buffered_retry_route") != (self.provider_attempt or {}).get("buffered_retry_route")):
                raise ValueError("The retry changed its saved buffered destination")
            if "stored_response_route" in body:
                from wairu.sessions.stored_response import validate_stored_response_route

                if (not self.opened.get("recover_openai_stored_responses")
                        or not body.get("replay_pin") or not body.get("completion", {}).get("stream") or self.budget_id):
                    raise ValueError("Stored OpenAI responses require an admitted direct recorded stream")
                stored = validate_stored_response_route(body["stored_response_route"])
                if self.category == "swarm-turn" and (
                    stored.target != self.worker.route.target or stored.destination_revision != self.worker.route.destination_revision
                ):
                    raise ValueError("The stored OpenAI response changed the native worker route")
            if retry and body.get("stored_response_route") != (self.provider_attempt or {}).get("stored_response_route"):
                raise ValueError("The retry changed its saved OpenAI response destination")
            if "replay_parts" in body:
                from wairu.sessions.provider_replay import valid_replay_parts

                if not body.get("replay_pin") or not valid_replay_parts(body["replay_parts"]):
                    raise ValueError("Invalid provider replay diagnostics")
            if "handoff_source_retirement" in body:
                from wairu.sessions.swarm_source_retirement import (
                    coding_source_revisions,
                    valid_source_retirement,
                )

                worker_retirement = (self.category == "swarm-turn" and self.opened.get("worker", {}).get("worktree")
                                     and (self.opened.get("compaction") or {}).get("worktree_retire_stale_sources"))
                coding_retirement = (self.category == "coding"
                                     and (self.coding_rolling_policy or {}).get("retire_stale_sources"))
                if (not (worker_retirement or coding_retirement) or not body.get("replay_pin")
                        or not valid_source_retirement(body["handoff_source_retirement"], {
                            sequence for _, sequence in coding_source_revisions(self, step).values()
                        })):
                    raise ValueError("Invalid recorded handoff source retirement")
            if "recent_source_retirement" in body:
                from wairu.sessions.search_source_retirement import native_workspace_search
                from wairu.sessions.swarm_source_retirement import (
                    coding_source_revisions,
                    valid_recent_source_retirement,
                )

                reads = {self.result_sequences[key] for key, row in self.results.items()
                         if row["step"] < step and (row["result"]["tool_name"] in ("read_file_lines", "read_file_ranges")
                                                   or row["result"].get("local_text_observation")
                                                   or (self.opened.get("search_source_history") is True
                                                       and native_workspace_search(row)))
                         and row.get("executed") is True and row["result"].get("success") is True}
                edits = {sequence for _, sequence in coding_source_revisions(self, step).values()}
                if (self.opened.get("retire_recent_sources") is not True or not body.get("replay_pin")
                        or not valid_recent_source_retirement(body["recent_source_retirement"], reads, edits)):
                    raise ValueError("Invalid recent source retirement receipt")
            if "staged_source_retirement" in body:
                from wairu.sessions.search_source_retirement import native_workspace_search
                from wairu.sessions.swarm_source_retirement import coding_source_revisions, valid_recent_source_retirement

                same_round = {self.result_sequences[key]: row for key, row in self.results.items() if row["step"] == step - 1}
                reads = {sequence for sequence, row in same_round.items() if native_workspace_search(row)}
                edits = {sequence for _, sequence in coding_source_revisions(self, step).values() if sequence in same_round}
                proof = body["staged_source_retirement"]
                if (self.opened.get("staged_search_source_history") is not True or not body.get("replay_pin")
                        or not valid_recent_source_retirement(proof, reads, edits)
                        or max(proof["read_results"]) >= max(proof["edit_results"])):
                    raise ValueError("Invalid staged source retirement receipt")
            if "live_source_retirement" in body:
                from wairu.sessions.live_native_sources import live_native_source_limits, valid_live_retirement

                if (not live_native_source_limits(self.opened) or not body.get("replay_pin")
                        or not valid_live_retirement(body["live_source_retirement"], self, step)):
                    raise ValueError("Invalid live native source retirement receipt")
            if "prior_live_source_retirement" in body:
                from wairu.sessions.prior_live_sources import admitted_prior_live_turn_limit, valid_prior_source_retirement

                if (not admitted_prior_live_turn_limit(self.opened) or not body.get("replay_pin")
                        or not valid_prior_source_retirement(body["prior_live_source_retirement"])):
                    raise ValueError("Invalid prior native source retirement receipt")
            if "live_search_edge_retirement" in body:
                from wairu.sessions.live_search_sources import valid_live_search_edges

                if (self.opened.get("live_search_source_history") is not True or not body.get("replay_pin")
                        or not valid_live_search_edges(body["live_search_edge_retirement"], self, step)):
                    raise ValueError("Invalid live workspace search relationship receipt")
            if "live_handoff_source_retirement" in body:
                from wairu.sessions.coding_handoff import _handoff
                from wairu.sessions.live_native_sources import live_native_source_limits, valid_live_handoff_retirement
                from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest

                worker_live = self.category == "swarm-turn" and live_native_source_limits(self.opened)
                if self.opened.get("interactive_compaction"):
                    cut = self.interactive_cut(step, apply_retry=True)
                else:
                    cut = (self.context_retry_handoff or {}).get("handoff") or self.rolling_cut or self.active_handoff
                proof = body["live_handoff_source_retirement"]
                reads = {int(key) for field in ("live_source_retirement", "live_search_edge_retirement")
                         for key in body.get(field, {})}
                if (not (worker_live or self.opened.get("live_rolling_source_history") is True)
                        or not body.get("replay_pin") or not cut
                        or not valid_live_handoff_retirement(proof, reads)
                        or proof["base_sha256"] != handoff_projection_digest(_handoff(cut), cut["text"])):
                    raise ValueError("Invalid live rolling source retirement receipt")
            if "summary_source_retirement" in body:
                from wairu.sessions.summary_source_retirement import valid_summary_retirement

                if (self.opened.get("summary_source_history") is not True or not self.active_handoff
                        or not body.get("replay_pin") or not valid_summary_retirement(body["summary_source_retirement"])):
                    raise ValueError("Invalid model summary source retirement")
            if "summary_source_snapshot" in body:
                from wairu.sessions.summary_source_retirement import valid_summary_snapshot

                previous = self.provider_attempt or {}
                snapshot = body["summary_source_snapshot"]
                if (not self.opened.get("summary_live_limits") or not self.active_handoff
                        or not body.get("replay_pin") or not valid_summary_snapshot(snapshot)
                        or (previous.get("step") == step and previous.get("summary_source_snapshot") != snapshot)):
                    raise ValueError("Invalid live model summary source snapshot")
            if "handoff_feedback_reuse" in body:
                from wairu.sessions.swarm_feedback_reuse import feedback_reuse_version, valid_feedback_reuse
                from wairu.sessions.worktree_read_context import native_numbered_pages

                allowed = {self.result_sequences[key] for call in self.steps.get(step - 1, {}).get("calls", ())
                           if (key := self.call_key(step - 1, call["id"])) in self.result_sequences
                           and native_numbered_pages(self.results.get(key, {}))}
                version = feedback_reuse_version(self.opened.get("compaction") or {})
                if (
                    self.category != "swarm-turn" or not self.opened.get("worker", {}).get("worktree")
                    or not version or not body.get("replay_pin")
                    or not valid_feedback_reuse(body["handoff_feedback_reuse"], allowed, expected_version=version)
                ):
                    raise ValueError("Invalid worktree handoff feedback reuse")
            if "tool_inventory" in body:
                from wairu.sessions.tool_inventory_receipts import valid_tool_inventory

                inventory = body["tool_inventory"]
                if (not valid_tool_inventory(inventory)
                        or inventory["runtime"] != body.get("completion", {}).get("runtime", inventory["runtime"])):
                    raise ValueError("Invalid saved tool inventory")
            if "saved_text_tool_withheld" in body and (
                self.opened.get("saved_text_requires_selector") is not True
                or body["saved_text_tool_withheld"] is not True
                or any(tool["name"] == SAVED_TEXT_READ_TOOL for tool in body.get("tool_inventory", {}).get("requested", ()))
            ):
                raise ValueError("Invalid saved text catalog decision")
            if "disabled_tool_catalog_sha256" in body and (
                self.opened.get("preserve_responses_tool_cache") is not True
                or body["step"] - 1 != self.check_reminder_step
                or not _valid_digest(body["disabled_tool_catalog_sha256"])
                or self.settled_tool_catalogs.get(body["step"] - 1) != body["disabled_tool_catalog_sha256"]
                or body.get("tool_inventory", {}).get("counts", {}).get("requested") != 0
            ):
                raise ValueError("The disabled tool declarations do not match the saved verifier request")
            if "mcp_catalog_sha256" in body and (
                self.category != "coding" or "tool_inventory" not in body or not _valid_digest(body["mcp_catalog_sha256"])
            ):
                raise ValueError("Invalid recorded MCP catalog binding")
            if "mcp_catalog_names" in body:
                names = body["mcp_catalog_names"]
                digest = body.get("mcp_catalog_sha256")
                if (digest is None or not valid_mcp_catalog_names(names)
                        or (not names) != (digest == contract_digest({}))):
                    raise ValueError("Invalid recorded MCP catalog names")
            if "mcp_catalog_blocked_names" in body:
                blocked = body["mcp_catalog_blocked_names"]
                if ("mcp_catalog_names" not in body or not valid_mcp_catalog_names(blocked)
                        or not set(blocked).isdisjoint(body["mcp_catalog_names"])):
                    raise ValueError("Invalid recorded blocked MCP catalog names")
            if self.opened.get("compaction") and (
                not self.context_pressure
                or body.get("pressure_sequence") != self.pressure_sequence(step)
            ):
                raise ValueError("The model step did not bind the recorded context decision")
            if self.tracks_file_instructions and body.get("instruction_sequence") != self.instruction_sequence:
                raise ValueError("The model step did not bind the admitted instruction scope")
            if self.reactive_context and (
                self.context_retry_stop
                or body.get("context_retry_sequence") != (self.context_retry or {}).get("sequence")
                or body.get("context_handoff_sequence") != self.retained_context_handoff_sequence
            ):
                raise ValueError("The model step did not bind the recorded context retry")
            self.inflight = body["step"]
            if "check_summary_inputs" in body:
                self.check_summary_inputs = body["check_summary_inputs"]
            self.provider_attempt = {**body, "sequence": sequence}
            if not retry or retry.get("source") != "spend_ledger":
                self.lite_pool_input_refusals.clear()
            self.pending_provider_retry = None
        elif kind == "attempt.retry_transport":
            retry = self.pending_provider_retry
            if (not retry or retry.get("source") is not None or "http_read_timeout" in retry
                    or body.get("retry_sequence") != retry["sequence"] or body.get("observed_sequence") != sequence - 1
                    or not self._supports_retry_timeout(body.get("http_read_timeout"))):
                raise ValueError("Invalid read timeout for the pending provider retry")
            retry = {**retry, "http_read_timeout": body["http_read_timeout"]}
            self.provider_retries[retry["observed_sequence"]] = retry
            self.retry_transport_reviews[body["observed_sequence"]] = retry["observed_sequence"]
            self.pending_provider_retry = retry
        elif kind in {
            "attempt.owner_retry", "attempt.capacity_retry", "attempt.undispatched_retry",
            "attempt.throttled_retry", "attempt.idle_retry", "attempt.buffered_retry", "attempt.buffered_unsent_retry",
        }:
            attempt = self.provider_attempt or {}
            if (
                not self.provider_retry_eligible or body["step"] != self.inflight
                or body["attempt_sequence"] != attempt["sequence"]
                or body["replay_pin"] != attempt["replay_pin"]
                or body["observed_sequence"] != sequence - 1
                or ("http_read_timeout" in body and (kind not in ("attempt.owner_retry", "attempt.capacity_retry")
                    or not self._supports_retry_timeout(body["http_read_timeout"])))
                # attempt.idle_retry relies on the shared scope predicate plus
                # the common retry fields above; no duplicate idle condition.
                or (kind == "attempt.idle_retry" and not self.idle_retry_scope(
                    step=body["step"], attempt_sequence=body["attempt_sequence"],
                    replay_pin=body["replay_pin"], observed_sequence=body["observed_sequence"],
                    cursor=sequence - 1,
                ))
                or (kind == "attempt.buffered_retry" and self.category != "swarm-turn")
                or (kind == "attempt.buffered_unsent_retry" and (
                    not self.buffered_unsent_retry_scope() or body.get("transport_scope") not in ("connect", "pool")
                    or ((self.category != "swarm-turn" or "certified" in body) and body.get("certified") is not True)
                ))
                or (kind == "attempt.capacity_retry" and (not attempt.get("capacity_queue")
                    or attempt.get("http_read_timeout") != body.get("http_read_timeout")))
                or (kind == "attempt.undispatched_retry" and (
                    (self.category != "coding" and not self.lite_pool_input_refusals)
                    or not self.budget_id or not (attempt.get("completion") or {}).get("spend")
                ))
                or (kind == "attempt.throttled_retry" and (
                    self.category != "coding" or not attempt.get("completion")
                    or (self.budget_id and (
                        self.managed_budget_route is None or attempt["completion"].get("spend") is not True
                        or body.get("held_attempt") != attempt["completion"]["key"]
                    ))
                    or (not self.budget_id and "held_attempt" in body)
                    or attempt.get("owner_retry_sequence") is not None
                    or self.throttle_retry_used(body["step"])
                    or type(body.get("retry_at_ms")) is not int or not 0 < body["retry_at_ms"] <= 2**63 - 1
                ))
            ):
                raise ValueError("Invalid provider retry authorization")
            retry = {**body, "sequence": sequence}
            if kind == "attempt.capacity_retry":
                retry["source"] = "capacity_queue"
            elif kind == "attempt.undispatched_retry":
                retry["source"] = "spend_ledger"
            elif kind == "attempt.throttled_retry":
                retry["source"] = "rate_limit"
            elif kind == "attempt.idle_retry":
                retry["source"] = "stream_idle"
            elif kind == "attempt.buffered_retry":
                retry["source"] = "buffered_transport"
            elif kind == "attempt.buffered_unsent_retry":
                retry["source"] = "buffered_unsent"
            self.provider_retries[body["observed_sequence"]] = retry
            self.pending_provider_retry = retry
            self.inflight = None
        elif kind in {"attempt.input_changed", "attempt.feedback_input_changed"}:
            attempt = self.provider_attempt or {}
            step = body.get("step")
            if self.inflight is None or step != self.inflight or (
                not (kind == "attempt.input_changed" and step == 0 and attempt.get("initial_input"))
                and not (kind == "attempt.feedback_input_changed" and step > 0 and attempt.get("completion"))
            ):
                raise ValueError("Invalid model input refusal receipt")
            self.input_refusals[step] = self.input_refusals.get(step, 0) + 1
            self.inflight = None
            retry = self.last_provider_retry
            if retry and attempt.get("owner_retry_sequence") == retry["sequence"]:
                self.pending_provider_retry = retry
        elif kind == "attempt.context_rejected" and self.reactive_context:
            step = body.get("step")
            rejection = body.get("rejection")
            if type(step) is not int or step != self.inflight or not isinstance(rejection, dict):
                raise ValueError("Invalid native context rejection receipt")
            if "api" in rejection and native_context_api(rejection) is None:
                raise ValueError("Invalid native context rejection API")
            if self.pool:
                self.pool.offer(rejection)
            elif self.budget_id or self.stream_category == "swarm-turn":
                if self.stream_category == "swarm-turn":
                    route = self.worker.route
                else:
                    binding = self.headless_context_binding if self.headless_context else self.opened
                    route = MemberRoute(**binding["budget_route"])
                if not isinstance(route, MemberRoute):
                    raise ValueError("The context rejection lacks its recorded route")
                if (rejection.get("provider"), rejection.get("instance"), rejection.get("model")) != (
                    route.provider, route.instance, route.model,
                ):
                    raise ValueError("The context rejection differs from the recorded budgeted route")
            if "input_limit" in rejection:
                self._validate_reactive_input_refusal(body)
            elif "limits" in rejection or "request_not_sent" in body:
                if (body.get("request_not_sent") is not True or not self.image_limits
                        or rejection.get("limits") != self.image_limits):
                    raise ValueError("The image rejection changed the recorded request limits")
            self.context_rejections[step] = self.context_rejections.get(step, 0) + 1
            self.last_context_rejection = {**body, "sequence": sequence}
            self.inflight = None
        elif kind == "context.retry.prepared" and self.reactive_context:
            if not self._valid_context_retry(body):
                raise ValueError("Invalid recorded context retry")
            self.context_retry = {**body, "sequence": sequence}
            self.context_retry_count += 1
            if "handoff" in body:
                self.context_retry_handoff = self.context_retry
            if "active_handoff" in body:
                self.context_retry_active_handoff = self.context_retry
            archive = body.get("active_handoff", body)
            self.saved_command_refs.update({entry["ref"]: entry["receipt"] for entry in archive.get("saved_commands", ())})
        elif kind == "context.retry.stopped" and self.reactive_context:
            step = body.get("step")
            retry = self.context_retry
            attempt_sequence = body.get("attempt_sequence")
            if "attempt_sequence" in body and (
                type(attempt_sequence) is not int or self.inflight != step or body.get("not_sent") is not True
                or attempt_sequence != (self.provider_attempt or {}).get("sequence")
            ):
                raise ValueError("Context retry stop does not bind its active model attempt")
            bound_continuation = (
                retry and retry.get("target") and type(step) is int and step > retry["step"]
                and self.inflight == step and body.get("not_sent") is True
            )
            image_route_refusal = (not self.last_context_rejection and self.image_limits
                                   and type(step) is int and self.inflight == step and body.get("not_sent") is True)
            # Native input preflight can refuse an adapter before producing rejection evidence.
            native_input_refusal = (
                self.direct_input_window and type(step) is int and attempt_sequence is not None
                and body.get("code") == "retry_refused"
            )
            if (
                self.context_retry_stop
                or (not (image_route_refusal or native_input_refusal) and (not self.last_context_rejection or (
                    step != self.last_context_rejection["step"] and not bound_continuation
                )))
                or not isinstance(body.get("reason"), str)
                or (self.inflight is not None and (self.inflight != body["step"] or not body.get("not_sent")))
            ):
                raise ValueError("Invalid context retry stop receipt")
            self.context_retry_stop = {**body, "sequence": sequence}
            self.inflight = None
        elif kind == "attempt.not_sent":
            if "pool_refusal_sequence" in body:
                self._validate_lite_pool_stop(body)
            step = body.get("step")
            required, available = body.get("required_input_tokens"), body.get("available_input_tokens")
            source = body.get("context_source")
            attempt = self.provider_attempt or {}
            options = self.opened.get("options", {})
            valid_source = (
                source is None or (source == "history_handoff" and (self.active_handoff or self.rolling_cut))
                or (source == "chat_request" and (
                    self.opened.get("response_token_reserve") is not None or self.requires_guarded_context(step)
                    or (self.budget_id and (attempt.get("completion") or {}).get("spend") is True)
                ))
                or (source == "inline_images" and step == 0 and (
                    options.get("attachment_references") or (
                        (self.image_limits or options.get("require_attachments")) and options.get("attachments")
                    )
                ))
                or (source == "request_guidance" and (
                    self.opened.get("workspace_instructions")
                    or ((self.guarded_feedback_context or self.direct_input_window) and type(step) is int and step > 0)
                    or (attempt.get("review_notices") or {}).get("records")
                    or (self.opened.get("interactive_compaction") and type(step) is int and (
                        attempt.get("steering") or any(self.steering_steps.get(i) for i in self.steps if i < step)
                    ))
                    or (self.stream_category == "swarm-turn" and (
                        attempt.get("guarded_input") or (self.rolling_cut or {}).get("retain_assignment")
                        or "send_peer_message" in (attempt.get("peer_input") or {}).get("tools", ())
                    ))
                ))
            )
            if (
                type(step) is not int or self.inflight != step
                or type(required) is not int or type(available) is not int or not 0 <= available < required
                or not valid_source
            ):
                raise ValueError("Invalid coding attempt preflight receipt")
            if "deferred_review_notices" in body:
                if (body["deferred_review_notices"] is not True or source is not None
                        or not (attempt.get("review_notices") or {}).get("records")
                        or step in self.deferred_review_notices or self.pending_provider_retry
                        or attempt.get("owner_retry_sequence") is not None):
                    raise ValueError("Only a proved no-send can defer the bound reviewer notices")
                self.deferred_review_notices.add(step)
                self.input_refusals[step] = self.input_refusals.get(step, 0) + 1
                self.inflight = None
                return
            self.rejections[step] = self.rejections.get(step, 0) + 1
            self.inflight = None
            self.last_preflight = {"step": step, "required_input_tokens": required, "available_input_tokens": available}
            self.last_preflight_sequence = sequence
            if source:
                self.last_preflight["context_source"] = source
            if step in self.compact_feedback:
                self.last_preflight["compacted_feedback"] = True
        elif kind == "context.pressure":
            from wairu.sessions.automatic_compaction import opening_pressure_reduced, valid_opening_pressure_bytes

            pin = body.get("handoff")
            initial = self.opened.get("history_handoff")
            fit_probes = body.get("opening_fit_probes")
            prompt_budget = body.get("budget")
            handoff_limit = body.get("continuation_handoff_limit_bytes")
            if (
                not self.opened.get("compaction") or self.context_pressure is not None
                or self.steps or self.inflight is not None or self.rejections
                or not isinstance(body.get("outcome"), str)
                or not valid_opening_pressure_bytes(self.opened["compaction"], body)
                or any(pin is None or type(body[field]) is not int or not 0 < body[field] < 2**53
                       for field in ("handoff_bytes", "handoff_source_messages") if field in body)
                or ("continuation_handoff_limit_bytes" in body and (
                    self.stream_category != "swarm-turn" or pin is None
                    or type(handoff_limit) is not int or handoff_limit <= 0
                    or handoff_limit != self.opened["compaction"].get("worktree_continuation_handoff_bytes")
                    or "handoff_bytes" not in body
                ))
                or ("research_references" in body and (
                    self.stream_category != "swarm-turn" or pin is None
                    or type(refs := body["research_references"]) is not int
                    or not 0 <= refs <= self.opened["compaction"].get("research_reference_bytes", -1)
                ))
                or ("opening_fit_probes" in body and (
                    self.stream_category != "swarm-turn" or type(fit_probes) is not int
                    or not 1 <= fit_probes <= self.opened["compaction"].get("opening_fit_attempts", 0)
                    or body.get("method") != "provider" or body["outcome"] not in ("compacted", "still_over_budget")
                    or not isinstance(prompt_budget, dict) or type(prompt_budget.get("prompt_tokens_available")) is not int
                    or type(body.get("after_tokens")) is not int
                    or (body["after_tokens"] > prompt_budget["prompt_tokens_available"]) != (
                        body["outcome"] == "still_over_budget"
                    )
                ))
                or (body["outcome"] == "compacted") != (pin is not None)
                or (pin is not None and (
                    not _valid_handoff_pin(pin) or pin["sequence"] != (initial["sequence"] + 1 if initial else 1)
                    or type(body.get("before_tokens")) is not int or type(body.get("after_tokens")) is not int
                    or not 0 <= body["after_tokens"] or body["before_tokens"] <= 0
                    or not opening_pressure_reduced(body)
                ))
            ):
                raise ValueError("Invalid recorded automatic compaction decision")
            self.context_pressure = {**body, "sequence": sequence}
        elif kind in (*ROLLING_COMPACTION_EVENTS, *ROLLING_SKIP_EVENTS, *ROLLING_TOKENIZER_FALLBACK_EVENTS):
            if error := self._rolling_event_error(kind, body):
                raise ValueError(error)
            skipped = kind in ROLLING_SKIP_EVENTS
            worker = kind == WORKER_COMPACTION_EVENT
            interactive = kind in (INTERACTIVE_COMPACTION_EVENT, INTERACTIVE_COMPACTION_SKIPPED)
            policy = (worker_rolling_policy(self.opened) if worker else
                      self.opened.get("interactive_compaction" if interactive else "headless_compaction"))
            if kind in ROLLING_TOKENIZER_FALLBACK_EVENTS:
                self.rolling_tokenizer_fallback = {**body, "sequence": sequence}
            elif skipped:
                self.rolling_skip = {**body, "sequence": sequence}
            else:
                self.rolling_cut = {**body, "sequence": sequence}
                if not worker and saved_commands_enabled(policy):
                    # Derived continuity bindings: selectors issued by earlier validated
                    # cuts keep resolving while the same receipt stays in the current roster.
                    self.saved_command_refs.update({entry["ref"]: entry["receipt"]
                                                    for entry in body["saved_commands"]})
        elif kind == "feedback.offloaded":
            record = self._feedback_offload_record(body)
            self.offloaded_feedback[record["step"]] = {**record, "sequence": sequence}
        elif kind == "feedback.compacted":
            step = body.get("step")
            projected = body.get("feedback")
            if (
                type(step) is not int or step < 1 or self.inflight is not None or not self.last_preflight
                or self.last_preflight["step"] != step or step in self.compact_feedback
                or not isinstance(projected, dict) or not projected
            ):
                raise ValueError("Invalid coding feedback projection")
            if not self._has_compact_feedback_sources(step, projected):
                raise ValueError("Coding feedback projection lacks a settled source")
            self.compact_feedback[step] = projected
            self.compact_sequences[step] = sequence
            self.last_preflight["compacted_feedback"] = True
        elif kind in TOOL_COMPACTION_EVENTS:
            step = body.get("step")
            if (
                body.keys() != {"step", "preflight_sequence"} or type(step) is not int
                or not self.can_compact_tool_annotations(step, kind)
                or body["preflight_sequence"] != self.last_preflight_sequence
            ):
                raise ValueError("Tool schema recovery requires a matching local context refusal")
            self.tool_schema_recovery = {**body, "kind": kind, "sequence": sequence}
        elif kind in {"attempt.settled", "attempt.reconciled"}:
            if body["calls"] and (reservation := self.active_read_edit_reservation(body["step"])):
                [call, *rest] = body["calls"]
                if rest or not matches_read_edit_recovery_call(
                    call, reservation, line_edits=self.opened.get("revisioned_line_patches") is True,
                ):
                    raise ValueError("The read recovery round only admits the bound local patch")
            if focus := self.opened.get("headless_repair_focus"):
                from wairu.sessions.repair_focus import matches_repair_focus

                if any(not matches_repair_focus(call, focus, body["step"]) for call in body["calls"]):
                    raise ValueError("Recorded tool call is outside the focused repair scope")
                if (editor := focused_correction_editor(self, body["step"])) and any(
                    call["name"] != editor for call in body["calls"]
                ):
                    raise ValueError("The last ordinary repair round requires the focused editor")
            if self.opened.get("verifier_only_run_command") and any(
                call["name"] == "run_command" and not matches_scoped_verifier_call(self.opened, call)
                for call in body["calls"]
            ):
                raise ValueError("Recorded shell call is outside the admitted verification commands")
            if self.tool_stall and body["calls"] and (
                self.check_reminder_step != body["step"] or not check_follows_tool_stall(self, body["step"])
            ):
                raise ValueError("A stalled coding turn can only admit its reserved verifier")
            if self.check_finish is not None and body["step"] >= self.check_finish["step"] and body["calls"]:
                raise ValueError("Verification synthesis cannot admit more tools")
            if (self.check_round_reserved and body["calls"]
                    and body["step"] >= self.ordinary_tool_round_limit and body["step"] != self.check_reminder_step):
                raise ValueError("The reserved tool round requires a reminder for the exact verifier")
            if body["step"] == self.boundary_argument_repair_step and len(body["calls"]) > 1:
                raise ValueError("The last-round argument correction admits one tool call")
            if self.check_reminder_step is not None and body["step"] >= self.check_reminder_step and body["calls"]:
                [call, *rest] = body["calls"]
                if (body["step"] != self.check_reminder_step or rest
                        or not matches_verifier_call(call, self.opened["required_check"], opening=self.opened)):
                    raise ValueError("A required-check reminder can only admit its exact verifier")
            if body["step"] in self.checkpoints and body["calls"]:
                [call, *rest] = body["calls"]
                if rest or not matches_verifier_call(call, self.checkpoint_command(body["step"]), opening=self.opened):
                    raise ValueError("An early verification checkpoint can only admit its exact verifier")
            if (("max_tool_rounds" in self.opened or self.opened.get("tool_limit_synthesis"))
                    and body["calls"] and body["step"] >= self.tool_round_limit):
                raise ValueError("A coding turn cannot admit tools beyond its recorded round limit")
            if "model_usage" in body and (
                self.stream_category not in {"coding", "swarm-turn"} or not valid_model_usage(body["model_usage"])
            ):
                raise ValueError("Invalid recorded model usage")
            if "context_observation" in body and (
                kind != "attempt.settled" or not self.interactive or not self.step_scoped
                or not valid_context_observation(body["context_observation"])
            ):
                raise ValueError("Invalid settled context observation")
            # Older readers ignore this optional headless measurement.
            if "headless_context_observation" in body and (
                kind != "attempt.settled" or self.interactive or self.stream_category != "coding" or not self.step_scoped
                or not valid_context_observation(body["headless_context_observation"])
            ):
                raise ValueError("Invalid settled headless context observation")
            if "worker_context_observation" in body and (
                kind != "attempt.settled" or self.stream_category != "swarm-turn" or not self.step_scoped
                or not valid_context_observation(body["worker_context_observation"])
            ):
                raise ValueError("Invalid settled worker context observation")
            if "tool_route" in body and (
                not body["calls"] or (body["tool_route"] is not None and ToolRoute.from_receipt(body["tool_route"]) is None)
            ):
                raise ValueError("Invalid provider tool route receipt")
            if "fork_boundary" in body:
                boundary = body["fork_boundary"]
                if (not self.interactive or body["calls"] or not isinstance(boundary, dict)
                        or set(boundary) != {"count", "digest", "assistant_id", "storage"}
                        or type(boundary["count"]) is not int or boundary["count"] <= self.opened["history"]["count"]
                        or not isinstance(boundary["assistant_id"], str) or not 1 <= len(boundary["assistant_id"]) <= 160
                        or not boundary["assistant_id"].isprintable()
                        or not all(_valid_digest(boundary[key]) for key in ("digest", "storage"))
                        or (kind == "attempt.reconciled" and body.get("assistant_id") != boundary["assistant_id"])):
                    raise ValueError("Invalid settled conversation fork boundary")
            if self.is_response_repair(body["step"]) and body["calls"]:
                raise ValueError("A structured response repair cannot admit tools")
            if body["step"] in self.findings_repairs and body["calls"]:
                raise ValueError("A findings repair cannot admit tools")
            if "unexpected_response_tool_call" in body and (
                not self.is_response_repair(body["step"]) or body["unexpected_response_tool_call"] is not True
            ):
                raise ValueError("Unexpected structured response repair marker")
            boundary_repair = "boundary_argument_repair" in body
            if boundary_repair and (
                body["boundary_argument_repair"] is not True or not isinstance(body.get("tool_rejection"), dict)
                or body["tool_rejection"].get("repair") is not True
                or not self.can_extend_argument_rejection(body["step"], body["tool_rejection"])
            ):
                raise ValueError("The recorded argument rejection cannot extend the tool limit")
            if "tool_rejection" in body:
                rejected = body["tool_rejection"]
                step = body["step"]
                policy = self.opened.get("host_tool_validation")
                reservation_blocks_repair = (
                    self.check_round_reserved
                    and type(step) is int and step + 1 >= self.ordinary_tool_round_limit
                )
                if (not isinstance(rejected, dict) or not {"reason", "repair"} <= rejected.keys() <= {"reason", "repair", "issue"}
                        or rejected["reason"] not in ("malformed", "rejected", HOST_TOOL_REJECTION)
                        or type(rejected["repair"]) is not bool
                        or type(step) is not int or step != self.inflight
                        or ((step == self.check_reminder_step or step in self.checkpoints
                             or reservation_blocks_repair and not boundary_repair) and rejected["repair"])
                        or body["calls"] or not _valid_digest(body.get("history"))
                        or body.get("tool_round_rejected") is not True):
                    raise ValueError("Invalid rejected tool proposal receipt")
                if "issue" in rejected:
                    issue = rejected["issue"]
                    if (
                        policy not in TOOL_DIAGNOSIS_POLICIES or rejected["reason"] == "malformed"
                        or not valid_tool_proposal_issue(issue)
                        or ("violations" in issue and policy not in TOOL_SCHEMA_POLICIES)
                        or (policy not in TOOL_SCHEMA_FIELD_POLICIES
                            and any(row["rule"] not in TOOL_SCHEMA_BOUND_RULES for row in issue.get("violations", ())))
                        or (any(row["rule"] in TOOL_SCHEMA_STRING_RULES for row in issue.get("violations", ()))
                            and not (self.stream_category == "coding" and self.opened.get("native_argument_repair_hint") is True))
                        or (not self.opened.get("native_argument_enum_repair_hint")
                            and any(row["rule"] == "enum" for row in issue.get("violations", ())))
                    ):
                        raise ValueError("Invalid recorded tool proposal diagnosis")
                if rejected["reason"] == HOST_TOOL_REJECTION:
                    limit = self.tool_round_limit
                    if not policy or (rejected["repair"] and (
                        policy not in FLAT_TOOL_REPAIR_POLICIES or step + 1 >= limit
                    )):
                        raise ValueError("Invalid host tool rejection receipt")
                if rejected["repair"]:
                    prior = {number: row["tool_rejection"] for number, row in self.steps.items()
                             if "tool_rejection" in row}
                    if not allow_tool_proposal_repair(policy, prior, step, rejected):
                        raise ValueError("Recorded tool proposal exceeded its repair allowance")
            if "swarm_service" in body:
                service = body["swarm_service"]
                if (not self.opened.get("swarm_scope", {}).get("allow_fork") or not isinstance(service, dict)
                    or not service.keys() <= {"provider", "model", "configured_instance"}
                    or any(not isinstance(value, str) or not value for value in service.values())
                    or not any(call["name"] == "agent_swarm" and call["arguments"].get("fork") is True
                               for call in body["calls"])):
                    raise ValueError("Invalid recorded swarm fork route")
            model_attempt = self.provider_attempt or {}
            if model_attempt.get("saved_text_tool_withheld") and any(
                call["name"] == SAVED_TEXT_READ_TOOL for call in body["calls"]
            ):
                raise ValueError("The model proposed a saved text reader withheld from this attempt")
            completion = model_attempt.get("completion", {})
            finish = body.get("stream_finish_reason")
            if "buffered_finish_reason" in body and (
                not self.records_buffered_finish_reason
                or not completion or completion.get("stream") or "stream_finish_reason" in body
                or body["buffered_finish_reason"] not in ("stop", "length") or body["calls"]
            ):
                raise ValueError("Invalid settled buffered finish evidence")
            spending = body.get("spend")
            if self.budget_id:
                fields = {"attempt", "model", "prompt_tokens", "completion_tokens"}
                if self.pool:
                    fields.update(("instance", "provider"))
                if self.managed_budget_route:
                    fields.update(("generation_sha256", "reported_fee_usd"))
                if (
                    completion.get("spend") is not True or not isinstance(spending, dict)
                    or set(spending) != fields
                    or (not self.pool and spending["attempt"] != completion["key"])
                    or not isinstance(spending["model"], str) or not spending["model"]
                    or any(type(spending[k]) is not int or spending[k] < 0
                           for k in ("prompt_tokens", "completion_tokens"))
                ):
                    raise ValueError("Invalid budgeted completion settlement")
                if self.managed_budget_route:
                    from wairu.sessions.spending import valid_managed_charge_fields

                    if (spending["model"] != self.managed_budget_route.model
                            or not valid_managed_charge_fields(spending)):
                        raise ValueError("Invalid managed coding settlement")
                if self.pool:
                    self.pool.require_spend(spending, completion["key"])
                    self.require_context_retry_member(spending, body["step"])
            elif "spend" in body:
                raise ValueError("Unexpected coding completion settlement")
            if completion.get("tool_stream") and (
                model_attempt["step"] != body["step"] or finish not in ("stop", "length", "tool_calls")
                or (body["calls"] and finish != "tool_calls")
            ):
                raise ValueError("Invalid settled native stream")
            if "truncated_tool_stream" in body:
                guarded_cutoff = (self.guarded_tool_cutoff_scope and spending is not None
                                  and model_attempt.get("accept_truncated_tool_stream") is True)
                unguarded_cutoff = (self.opened.get("max_output_tokens")
                                    and self.opened.get("output_limit_redraft") in OUTPUT_LIMIT_REDRAFT_POLICIES)
                if (body["truncated_tool_stream"] is not True or finish != "length" or body["calls"]
                        or not completion.get("tool_stream") or not (guarded_cutoff or unguarded_cutoff)):
                    raise ValueError("Invalid recorded native tool cutoff")
            if "retry_truncated_tool_stream" in body and (
                body["retry_truncated_tool_stream"] is not True or body.get("truncated_tool_stream") is not True
                or not _valid_digest(body.get("history")) or not self.can_retry_truncated_tool_proposal(body["step"])
            ):
                raise ValueError("Invalid recorded native tool cutoff recovery")
            if kind == "attempt.reconciled":
                attempt = self.recoverable_provider_attempt
                step, assistant = body["step"], body.get("assistant_id")
                if (
                    not attempt or step in self.steps or step != attempt["step"]
                    or body.get("attempt_sequence") != attempt["sequence"]
                    or body["runtime"] != attempt["completion"]["runtime"]
                    or not isinstance(assistant, str) or not assistant
                    or (body["calls"] and body.get("request_id") != assistant)
                    or (not completion.get("tool_stream") and (
                        (finish not in ("stop", "length") or body["calls"])
                        if completion.get("stream") else "stream_finish_reason" in body
                    ))
                ):
                    raise ValueError("Invalid reconciled model step")
                self.reconciled_attempts[step] = {
                    "step": step, "sequence": sequence, "attempt_sequence": attempt["sequence"],
                    **({"stream_finish_reason": finish} if finish else {}),
                }
                self.pending_provider_retry = None
            packet = (self.provider_attempt or {}).get("review_notices")
            if packet is not None:
                cursor = body.get("review_notice_cursor")
                if type(cursor) is not int or cursor != notice_tip(packet):
                    raise ValueError("The settled model request changed the reviewer notice cursor")
                self.review_notice_cursor = cursor
            elif "review_notice_cursor" in body:
                raise ValueError("The model request did not bind a reviewer notice cursor")
            self.steps[body["step"]] = body
            retry = self.context_retry or {}
            if (retry.get("step") == body["step"] and retry["sequence"] == model_attempt.get("context_retry_sequence")
                    and (feedback := retry.get("feedback"))):
                self.settled_retry_feedback[body["step"]] = {"feedback": feedback, "sequence": retry["sequence"]}
            if inventory := (self.provider_attempt or {}).get("tool_inventory"):
                self.settled_tool_catalogs[body["step"]] = inventory["request_sha256"]
            self.step_sequences[body["step"]] = sequence
            loop_policy = self.opened.get("repeated_tool_failure")
            if body["calls"] and loop_policy in (
                ORDERED_READ_CYCLE_POLICY, *CONTEXTUAL_READ_CYCLE_POLICIES,
            ):
                read_context = (
                    self.instruction_sequence, contract_digest(self.active_handoff),
                    (self.context_retry or {}).get("sequence"),
                )
                if loop_policy in CONTEXTUAL_READ_CYCLE_POLICIES:
                    read_context += (body.get("tool_route"), body.get("runtime"))
                if loop_policy in FAILURE_CYCLE_POLICIES:
                    read_context += (body.get("review_notice_cursor"),)
                self._read_cycle_context[body["step"]] = read_context
            self.inflight = None
        elif kind == "approval.decided":
            key = self.call_key(body.get("step"), body["call_id"])
            request = self.requests.get(key)
            if self.opened.get("participant_guidance", {}).get("patch_paths") and (
                not request or request["tool"] != PATCH_FILES or self._reviewed_call(request) is None
                or key in self.approvals or not self._matches_review_decision(request, body, sequence)
                or body.get("source") not in {None, OPERATOR_DENIAL_SOURCE, PARTICIPANT_VETO_SOURCE}
            ):
                raise ValueError("A participant patch needs the owner's exact review decision.")
            if self.opened.get("headless_review") and (request or "request_id" in body):
                if (not request or key in self.approvals or not self._matches_review_decision(request, body, sequence)):
                    raise ValueError("The recorded approval differs from its reviewed proposal")
            if "participant_veto" in body or body.get("source") == PARTICIPANT_VETO_SOURCE:
                from wairu.sessions.participant_review import valid_veto_decision

                if (body.get("source") != PARTICIPANT_VETO_SOURCE or "shell_grant" in body
                        or not self.opened.get("participant_guidance", {}).get("patch_paths")
                        or not request or key in self.approvals or not self._matches_review_decision(request, body, sequence)
                        or not valid_veto_decision(request, body)):
                    raise ValueError("Invalid recorded participant patch veto")
            elif "denial_reason" in body or body.get("source") == OPERATOR_DENIAL_SOURCE:
                if (
                    body.get("source") != OPERATOR_DENIAL_SOURCE or body.get("approved") is not False
                    or not request or key in self.approvals or "shell_grant" in body
                    or not self._matches_review_decision(request, body, sequence)
                    or normalize_denial_reason(body.get("denial_reason")) != body["denial_reason"]
                ):
                    raise ValueError("Invalid recorded operator denial reason")
            elif body.get("source") == SHELL_GRANT_SOURCE or "shell_grant" in body:
                if (body.get("source") != SHELL_GRANT_SOURCE or body.get("approved") is not True
                        or not request or not _shell_grant_review(self, request, body.get("shell_grant"))
                        or not self._matches_review_decision(request, body, sequence)
                        or body.get("reviewed_at") != request["sequence"]):
                    raise ValueError("Invalid remembered shell approval decision")
            elif "source" in body:
                request = self.requests.get(key, {})
                if (body["source"] != WORKSPACE_EDIT_PERMISSION or body["approved"] is not True
                        or not request or not workspace_edit_review(self, request)
                        or any(body.get(field) != request.get(field)
                               for field in ("request_id", "file", "files"))
                        or body.get("reviewed_at") != request["sequence"]):
                    raise ValueError("Invalid workspace edit permission decision")
            if "diff" in body and (
                self.interactive or not isinstance(body["diff"], str) or len(body["diff"].encode()) > SAVED_EDIT_DIFF_LIMIT
                or not (body.get("file") or body.get("files"))
            ):
                raise ValueError("Invalid saved edit preview")
            if "index_job" in body and (
                not _valid_index_review(body["index_job"])
                or not any(row["id"] == body["call_id"] and row["name"] == START_CODE_INDEX
                           for row in self.steps.get(body.get("step"), {}).get("calls", ()))
                or (self.interactive and (self.requests.get(key) or {}).get("index_job") != body["index_job"])
            ):
                raise ValueError("Invalid approval for a background code index")
            if "swarm_job" in body and (
                self.requests.get(key, {}).get("swarm_job") != body["swarm_job"]
                or self._swarm_job_launch(body) is None
            ):
                raise ValueError("Invalid approval for a background swarm review")
            if "swarm_message" in body and (
                self.requests.get(key, {}).get("swarm_message") != body["swarm_message"]
                or self._swarm_steering(body) is None
            ):
                raise ValueError("Invalid approval for a reviewer instruction")
            if "managed_job" in body and (
                not self._valid_managed_review(body)
                or (self.interactive and (self.requests.get(key) or {}).get("managed_job") != body["managed_job"])
            ):
                raise ValueError("Invalid approval for a managed job")
            self.approvals[key] = body
            self.approval_sequences[key] = sequence
        elif kind == "approval.requested" and (self.interactive or self.opened.get("headless_review")):
            key = self.call_key(body["step"], body["call_id"])
            if self.opened.get("headless_review") and (key in self.requests or self._reviewed_call(body) is None):
                raise ValueError("Unknown proposal for recorded headless approval")
            if self.opened.get("headless_review_only") is not None and body["tool"] not in self.opened["headless_review_only"]:
                raise ValueError("Approval request outside the recorded review scope")
            if "index_job" in body and (body["tool"] != START_CODE_INDEX or not _valid_index_review(body["index_job"])):
                raise ValueError("Invalid review for a background code index")
            if "swarm_job" in body and (body["tool"] not in SWARM_JOB_START_TOOLS or self._swarm_job_launch(body) is None):
                raise ValueError("Invalid review for a background swarm job")
            if "swarm_message" in body and (body["tool"] != STEER_SWARM or self._swarm_steering(body) is None):
                raise ValueError("Invalid review for a reviewer instruction")
            if "swarm_routes_sha256" in body and (
                body["tool"] != "agent_swarm" or not isinstance(body["swarm_routes_sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", body["swarm_routes_sha256"])
                or self._reviewed_call(body) is None
            ):
                raise ValueError("Invalid Swarm route approval")
            if "managed_job" in body and (body["tool"] != START_MANAGED_JOB or not self._valid_managed_review(body)):
                raise ValueError("Invalid review for a managed job")
            self.requests[key] = {**body, "sequence": sequence}
        elif kind in ("question.requested", "question.form.requested", "question.background.requested"):
            self._apply_question(body, sequence, kind.rsplit(".", 1)[0])
        elif kind in ("question.resolved", "question.form.resolved", "question.background.resolved"):
            self._apply_question_resolution(body, sequence, kind.rsplit(".", 1)[0])
        elif kind == "recovery.blocked":
            if "provider_failure" in body:
                attempt = self.recoverable_provider_attempt
                if (
                    self.category != "swarm-turn" or body["state"] != "provider_outcome_unknown"
                    or not attempt or attempt["completion"].get("stream") or self.inflight != attempt["step"]
                    or body.get("step") != attempt["step"] or body.get("attempt_sequence") != attempt["sequence"]
                    or not unconfirmed_buffered_failure(body["provider_failure"])
                ):
                    raise ValueError("Transport failure must refer to the unconfirmed buffered worker request")
            self.blocked = body
        elif kind == "effect.started":
            key = self.call_key(body.get("step"), body["call_id"])
            if (swarm_usage := coding_swarm_batch_usage(self)) and any(
                call["id"] == body["call_id"] and call["name"] == "agent_swarm"
                for call in self.steps.get(body.get("step"), {}).get("calls", ())
            ):
                if key in self.effects or swarm_usage["started"] >= swarm_usage["limit"]:
                    raise ValueError(SWARM_BATCH_LIMIT_MESSAGE)
            validate_verifier_edit_observation(self, kind, body)
            proof = body.get("proof")
            request = self.requests.get(key) or {}
            if "private_council_approval_at" in body and not (isinstance(proof, dict) and "private_council" in proof):
                raise ValueError("A recovered Council approval requires its exact private effect")
            if isinstance(proof, dict) and "local_shell" in proof and (
                key in self.effects or key in self.results or not matches_local_shell(self, body.get("step"), key, proof)
            ):
                raise ValueError("Local shell effect differs from its approved invocation")
            if isinstance(proof, dict) and "participant_consult" in proof:
                from wairu.sessions.participant_consult import PARTICIPANT_CONSULT_TOOLS, consultation_limit_reached, participant_consult_proof

                step = body.get("step")
                scope = self.opened.get("participant_guidance", {}).get("consult")
                call = next((row for row in self.steps.get(step, {}).get("calls", ())
                             if row["id"] == body["call_id"] and row["name"] in PARTICIPANT_CONSULT_TOOLS), None)
                if (not scope or call is None or key in self.effects or key in self.results
                        or consultation_limit_reached(self, scope)
                        or proof != {"participant_consult": participant_consult_proof(self, step, call)}):
                    raise ValueError("The recorded participant consultation exceeds its admitted scope.")
            elif "participant_guidance" in self.opened and not (
                self.opened["participant_guidance"].get("patch_paths") and isinstance(proof, dict)
                and set(proof) == {"patch_files"}
            ):
                raise ValueError("Participant advice requires an owner-approved scoped patch.")
            if isinstance(proof, dict) and {"undo_token", "patch_files", "publication"} & proof.keys():
                self.check_native_file_effect(body)
            if (self.opened.get("editor_edit_handoff") and request.get("tool") in MUTATING_FILE_TOOLS
                    and not (isinstance(proof, dict) and "editor_handoff" in proof)):
                raise ValueError("Recorded local edit lacks its editor handoff")
            if isinstance(proof, dict) and "editor_handoff" in proof:
                offer = proof["editor_handoff"]
                approval = self.approvals.get(key)
                if (
                    not self.opened.get("editor_edit_handoff") or key in self.effects or key in self.results
                    or set(proof) != {"editor_handoff"} or not isinstance(offer, dict)
                    or offer.get("request_id") != request.get("request_id")
                    or not approval or approval.get("approved") is not True or not isinstance(request.get("diff"), str)
                    or len(request["diff"].encode()) > EDITOR_HANDOFF_DIFF_LIMIT
                ):
                    raise ValueError("Invalid recorded editor handoff")
                if request.get("tool") == PATCH_FILES:
                    calls = self.steps.get(body.get("step"), {}).get("calls", ())
                    if (self.opened.get("editor_patch") != "handoff" or not valid_editor_patch_offer(offer, approval)
                        or offer["files"] != request.get("files") or not self.allows_patch_targets(offer["files"])
                        or len(calls) != 1 or calls[0]["id"] != body["call_id"] or calls[0]["name"] != PATCH_FILES):
                        raise ValueError("Invalid recorded editor patch handoff")
                elif (request.get("tool") not in MUTATING_FILE_TOOLS or approval.get("file") != request.get("file")
                      or not valid_single_editor_offer(offer, approval)):
                    raise ValueError("Invalid recorded editor handoff")
            if isinstance(proof, dict) and "private_council" in proof:
                step = body.get("step")
                call = next((entry for entry in self.steps.get(step, {}).get("calls", ())
                             if entry["id"] == body["call_id"] and entry["name"] == "agent_council"), None)
                scope = self.opened.get("private_council_scope")
                if (self.stream_category != "coding" or not scope or call is None or key in self.effects or key in self.results
                        or not (scope["automatic"] or self.approvals.get(key, {}).get("approved") is True)
                        or proof != {"private_council": council_effect(self, step, call)}):
                    raise ValueError("Invalid recorded private Council invocation")
                if "private_council_approval_at" in body and (
                    type(body["private_council_approval_at"]) is not int
                    or body["private_council_approval_at"] != self.private_council_approval_cursor(step, call)
                ):
                    raise ValueError("The recovered private Council differs from its saved approval")
            if isinstance(proof, dict) and "swarm" in proof:
                effect = proof["swarm"]
                reviewed = effect.get("reviewed_routes") if isinstance(effect, dict) else None
                request = self.requests.get(key)
                call = next((call for call in self.steps.get(body["step"], {}).get("calls", ())
                             if call["id"] == body["call_id"] and call["name"] == "agent_swarm"), None)
                if (not self.opened.get("swarm_scope") or call is None or key in self.effects
                    or self.approvals.get(key, {}).get("approved") is not True or set(proof) != {"swarm"}
                    or not isinstance(effect, dict) or not _valid_identifier(effect.get("batch"))
                    or (reviewed is not None and (not isinstance(reviewed, str) or not re.fullmatch(r"[a-f0-9]{64}", reviewed)))
                    or (request and request.get("swarm_routes_sha256") != reviewed)
                    or effect != swarm_effect(self, body["step"], call, effect["batch"], reviewed_routes=reviewed)):
                    raise ValueError("Invalid recorded swarm effect binding")
            if isinstance(proof, dict) and "program" in proof:
                call = next((call for call in self.steps.get(body["step"], {}).get("calls", ())
                             if call["id"] == body["call_id"] and call["name"] == PROGRAM_TOOL), None)
                if (
                    not self.program_profile or call is None or key in self.effects or key in self.results
                    or set(proof) != {"program"}
                    or not valid_effect(proof["program"], owner_scope(self.id, body["step"], call))
                ):
                    raise ValueError("Invalid recorded coding program link")
            if isinstance(proof, dict) and "swarm_message" in proof:
                decision = self.approvals.get(key, {})
                steering = self._swarm_steering(decision)
                if (key in self.effects or key in self.results or decision.get("approved") is not True
                        or steering is None or proof != {"swarm_message": steering[2]}):
                    raise ValueError("Recorded instruction differs from its approval")
            if isinstance(proof, dict) and "process_job" in proof:
                step = body.get("step")
                call = next((row for row in self.steps.get(step, {}).get("calls", ())
                             if row["id"] == body["call_id"] and row["name"] in JOB_START_TOOLS), None)
                decision = self.approvals.get(key, {})
                if (not self.step_scoped or self.stream_category != "coding" or call is None or key in self.effects
                        or decision.get("approved") is not True
                        or proof["process_job"] != recorded_job_id(self.id, step, body["call_id"])):
                    raise ValueError("Invalid recorded background job binding")
                if call["name"] == START_CODE_INDEX:
                    index_job = decision.get("index_job") or {}
                    command = proof.get("command_sha256")
                    if (set(proof) != {"process_job", "command_sha256"} or not _valid_digest(command)
                            or index_job.get("command_sha256") != command
                            or (self.interactive and request.get("index_job") != index_job)):
                        raise ValueError("Recorded index job differs from its approval")
                elif call["name"] in SWARM_JOB_START_TOOLS:
                    launch = self._swarm_job_launch(decision)
                    if (launch is None or set(proof) != {"process_job", "command_sha256"}
                            or proof["command_sha256"] != launch.approval["command_sha256"]):
                        raise ValueError("Recorded background swarm differs from its approval")
                elif set(proof) != {"process_job"}:
                    raise ValueError("Invalid recorded background command")
            if isinstance(proof, dict) and "managed_job" in proof:
                decision = self.approvals.get(key, {})
                review = decision.get("managed_job")
                if (key in self.effects or key in self.results or set(proof) != {"managed_job"}
                        or decision.get("approved") is not True or review is None
                        or proof["managed_job"] != contract_digest(review)):
                    raise ValueError("Recorded managed job differs from its approval")
            if isinstance(proof, dict) and "foreground_job" in proof:
                step = body.get("step")
                call = next((call for call in self.steps.get(step, {}).get("calls", ())
                             if call["id"] == body["call_id"] and call["name"] == FOREGROUND_TOOL), None)
                if (not self.step_scoped or self.stream_category != "coding" or key in self.effects
                        or proof.keys() - {"foreground_job", "verifier_edit_plan_sha256", "spec_verifier_item_sha256"}
                        or self.approvals.get(key, {}).get("approved") is not True
                        or proof["foreground_job"] != recorded_job_id(self.id, step, body["call_id"])
                        or call is None):
                    raise ValueError("Invalid recorded foreground job binding")
                if "verifier_edit_plan_sha256" in proof and (
                    not observes_verifier_edits(self, kind, body)
                    or proof["verifier_edit_plan_sha256"] != contract_digest(verifier_edit_plan(self))
                ):
                    raise ValueError("The supervised verifier differs from its approved edit images")
                if "spec_verifier_item_sha256" in proof:
                    from wairu.spec_verification import supervised_spec_item

                    item = supervised_spec_item(self.opened, call)
                    if (item is None or self.opened.get("supervise_required_check") is not True
                            or proof["spec_verifier_item_sha256"] != contract_digest(item)):
                        raise ValueError("The supervised verifier differs from its approved spec inputs")
            if isinstance(proof, dict) and "local_read" in proof:
                step = body.get("step")
                readers = LOCAL_FILE_READS if self.stream_category == "coding" else WORKER_REPEATABLE_READS
                if (
                    key in self.effects
                    or set(proof) != {"local_read"} or proof["local_read"] is not True
                    or not any(call["id"] == body["call_id"] and call["name"] in readers
                               and self.repeatable_local_read(call["name"])
                               and (call["name"] != READ_EDITOR_TOOL or self.opened.get("editor_reader") == EDITOR_READER_VERSION)
                               for call in self.steps.get(step, {}).get("calls", ()))
                ):
                    raise ValueError("Invalid recorded local read binding")
            if isinstance(proof, dict) and ("local_code_search" in proof or "local_whole_file_read" in proof):
                marker, tool_name, label = (
                    ("local_code_search", "search_code", "local code search") if "local_code_search" in proof
                    else ("local_whole_file_read", "read_file", "whole-file read")
                )
                binding = proof[marker]
                call = next((row for row in self.steps.get(body.get("step"), {}).get("calls", ())
                             if row["id"] == body["call_id"] and row["name"] == tool_name), None)
                if (
                    self.stream_category != "coding" or not self.repeatable_file_reads
                    or key in self.effects or key in self.results or call is None
                    or set(proof) != {marker} or not isinstance(binding, dict)
                    or set(binding) != {"scope_sha256", "arguments_sha256"}
                    or not _valid_digest(binding["scope_sha256"])
                    or binding["arguments_sha256"] != contract_digest(call["arguments"])
                ):
                    raise ValueError(f"Invalid recorded {label} binding")
            if isinstance(proof, dict) and MOUNTED_SEARCH_PROOF in proof:
                if (
                    self.stream_category != "swarm-turn" or not self.step_scoped or key in self.effects
                    or "worktree" not in self.opened.get("worker", {})
                    or set(proof) != {MOUNTED_SEARCH_PROOF} or proof[MOUNTED_SEARCH_PROOF] is not True
                    or not any(call["id"] == body["call_id"] and call["name"] == INDEX_READER
                               for call in self.steps.get(body.get("step"), {}).get("calls", ()))
                ):
                    raise ValueError("Invalid recorded mounted index search")
            if isinstance(proof, dict) and "mcp_contract" in proof and (
                self.opened.get("mcp_output") != MCP_OUTPUT_VERSION or set(proof) != {"mcp_contract"}
                or not _valid_digest(proof["mcp_contract"])
            ):
                raise ValueError("Invalid recorded MCP tool contract")
            if isinstance(proof, dict) and "job_wait_until" in proof:
                wait = next((call for call in self.steps.get(body.get("step"), {}).get("calls", ())
                             if call["id"] == body["call_id"] and call["name"] in JOB_WAIT_TOOLS), None)
                deadline = proof["job_wait_until"]
                if (
                    not self.step_scoped or self.stream_category != "coding" or self.planning or key in self.effects
                    or set(proof) != {"job_wait_until"} or type(deadline) is not float or not math.isfinite(deadline)
                    or deadline <= 0 or wait is None
                    or not valid_job_wait_seconds(wait["arguments"].get("wait_seconds", MAX_JOB_WAIT_SECONDS))
                ):
                    raise ValueError("Invalid recorded job wait binding")
            if isinstance(proof, dict) and "research_job" in proof:
                from wairu.sessions.research_recovery import RESEARCH_RECOVERABLE_TOOLS

                calls = self.steps.get(body.get("step"), {}).get("calls", ())
                if (not self.step_scoped or key in self.effects or key in self.results
                        or set(proof) != {"research_job"} or not _valid_digest(proof["research_job"])
                        or not any(call["id"] == body["call_id"]
                                   and call["name"] in RESEARCH_RECOVERABLE_TOOLS for call in calls)):
                    raise ValueError("Invalid recorded research job binding")
            if isinstance(proof, dict) and "terminal_control" in proof:
                step = body.get("step")
                call = next((row for row in self.steps.get(step, {}).get("calls", ()) if row["id"] == body["call_id"]), None)
                if (not self.step_scoped or self.stream_category != "coding" or self.planning
                        or key in self.effects or key in self.results or call is None
                        or self.approvals.get(key, {}).get("approved") is not True
                        or proof != terminal_control_proof(self.id, step, call)):
                    raise ValueError("Recorded terminal dispatch differs from its approval")
            self.effects[key] = body
            self.effect_sequences[key] = sequence
        elif kind in {"tool_hook.started", "tool_hook.settled"}:
            self._apply_tool_hook(kind, body, sequence)
        elif kind == "tool.result":
            result = body["result"]
            key = self.call_key(body.get("step"), result["call_id"])
            validate_verifier_edit_observation(self, kind, body)
            reason = self.approvals.get(key, {}).get("denial_reason")
            if result.get("denial_reason") != reason or (reason is not None and (
                result.get("error_code") != "denied" or result.get("success") is not False
                or body.get("executed") is not False or body.get("pending") is not None or key in self.effects
            )):
                raise ValueError("Tool feedback differs from the recorded operator denial")
            if "mcp_owner_result" in body or result.get("recovery") == MCP_OWNER_RESULT:
                validate_mcp_owner_result(self, body, sequence)
            if "shell_owner_result" in body or result.get("recovery") == SHELL_OWNER_RESULT:
                validate_shell_owner_result(self, body, sequence)
            proof = self.effects.get(key, {}).get("proof") or {}
            if "compact_line_json" in result and (
                result["compact_line_json"] is not True or self.opened.get("compact_numbered_feedback") is not True
                or not self.step_scoped or proof != {"local_read": True} or key in self.results
                or body.get("executed") is not True or body.get("pending") is not None
                or result.get("tool_name") != "read_file_lines" or result.get("success") is not True
                or result.get("file_page") is not True or "recovery" in result
                or not any(call["id"] == result["call_id"] and call["name"] == "read_file_lines"
                           for call in self.steps.get(body.get("step"), {}).get("calls", ()))
            ):
                raise ValueError("Compact line feedback lacks a settled native numbered read")
            if "compact_range_feedback" in result or "classify_source_ranges" in result:
                call = next((call for call in self.steps.get(body.get("step"), {}).get("calls", ())
                             if call["id"] == result["call_id"] and call["name"] == "read_file_ranges"), None)
                payload = result.get("result")
                policy = self.opened.get("host_tool_validation")
                if (
                    policy not in COMPACT_RANGE_FEEDBACK_POLICIES
                    or result.get("compact_range_feedback") is not True or result.get("tool_name") != "read_file_ranges"
                    or (policy in SOURCE_RANGE_OUTCOME_POLICIES and result.get("classify_source_ranges") is not True)
                    or (policy not in SOURCE_RANGE_OUTCOME_POLICIES and "classify_source_ranges" in result)
                    or proof != {"local_read": True} or key in self.results or body.get("executed") is not True
                    or body.get("pending") is not None or result.get("success") is not True or "recovery" in result
                    or not call or not isinstance(ranges := call["arguments"].get("ranges"), list)
                    or not isinstance(payload, dict) or set(payload) != {"results"}
                    or not isinstance(pages := payload["results"], list) or len(pages) != len(ranges)
                    or not all(isinstance(page, dict) for page in pages)
                ):
                    raise ValueError("Compact range feedback lacks a settled native batch read")
            if "local_text_read" in result and (
                result["local_text_read"] is not True or self.stream_category != "coding" or not self.step_scoped
                or key not in self.effects or key in self.results or (proof and set(proof) != {"local_whole_file_read"})
                or body.get("executed") is not True
                or body.get("pending") is not None or result.get("success") is not True
                or result.get("tool_name") != "read_file" or "recovery" in result
                or not valid_local_text_result(result.get("result"))
                or not any(call["id"] == result["call_id"] and call["name"] == "read_file"
                           for call in self.steps.get(body.get("step"), {}).get("calls", ()))
            ):
                raise ValueError("Recorded text read does not match a settled local read_file invocation")
            if "local_text_edit_source" in result and (
                self.opened.get(LAST_EDIT_WHOLE_FILE_READS) is not True or not self.revisioned_file_reads
                or result.get("local_text_read") is not True or set(proof) != {"local_whole_file_read"}
                or result["result"].get("revision_status") != "complete"
                or result["local_text_edit_source"] not in self.opened["required_edit_paths"]
            ):
                raise ValueError("Whole-file edit source requires a complete recorded read of a named edit path")
            if "local_text_source" in result:
                source = result["local_text_source"]
                policy = self.coding_rolling_policy
                worker_source = self.stream_category == "swarm-turn" and worker_saved_text_enabled(self)
                if not (worker_source or retains_whole_file_source(self)) or not valid_saved_text_source(source):
                    raise ValueError("Invalid saved text read source")
                if result.get("local_text_read") is not True:
                    page = result.get("result")
                    if (
                        not (worker_source or (self.stream_category == "coding" and saved_numbered_reads_enabled(policy)))
                        or not self.step_scoped or key in self.results or proof not in ({}, {"local_read": True})
                        or (key not in self.effects and not (worker_source and self.opened["worker"].get("worktree")))
                        or body.get("executed") is not True or body.get("pending") is not None
                        or result.get("success") is not True or result.get("file_page") is not True
                        or result.get("tool_name") != "read_file_lines" or "recovery" in result
                        or not isinstance(page, dict) or page.get("path") != str(Path(saved_text_root(self)) / source)
                        or not isinstance(revision := page.get("revision"), str)
                        or re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is None
                        or not isinstance(page.get("lines"), list)
                        or not any(call["id"] == result["call_id"] and call["name"] == "read_file_lines"
                                   for call in self.steps.get(body.get("step"), {}).get("calls", ()))
                    ):
                        raise ValueError("Recorded numbered page does not match a settled local read_file_lines invocation")
            if "local_text_observation" in result:
                source = result["local_text_observation"]
                if (self.opened.get("whole_file_source_history") is not True or result.get("local_text_read") is not True
                        or not isinstance(source, dict) or source.keys() != {"path", "revision"}
                        or not valid_saved_text_source(source["path"])
                        or ("local_text_source" in result and source["path"] != result["local_text_source"])
                        or ((revision := source["revision"]) is not None
                            and (not isinstance(revision, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", revision)))
                        or (result["result"].get("revision_status") == "complete"
                            and source["revision"] != result["result"].get("revision"))):
                    raise ValueError("Invalid local whole-file source observation")
            if "local_grep_observation" in result:
                from wairu.sessions.darwin_source_history import grep_source_cursors, saved_grep_payload
                from wairu.sessions.saved_text_reads import saved_grep_reads_enabled

                payload = saved_grep_payload(body)
                if (not (self.opened.get("live_grep_source_history") is True or saved_grep_reads_enabled(self))
                        or not self.step_scoped or key not in self.effects or key in self.results
                        or (proof and proof != {"local_read": True}) or "recovery" in result
                        or result["local_grep_observation"] is not True or body.get("pending") is not None
                        or not payload or not grep_source_cursors(payload, Path(self.workspace))
                        or not any(call["id"] == result["call_id"] and call["name"] == "grep"
                                   for call in self.steps.get(body.get("step"), {}).get("calls", ()))):
                    raise ValueError("Invalid local grep source observation")
            if "terminal_control" in proof or result.get("recovery") == TERMINAL_CONTROL_ADOPTED:
                step = body.get("step")
                call = next((row for row in self.steps.get(step, {}).get("calls", ()) if row["id"] == result["call_id"]), None)
                if ("terminal_control" not in proof or key in self.results or body.get("executed") is not True
                        or body.get("pending") is not None or call is None or result.get("tool_name") != call["name"]
                        or result.get("success") is not True or result.get("result") != terminal_control_result(call)
                        or result.get("recovery") not in (None, TERMINAL_CONTROL_ADOPTED)):
                    raise ValueError("Recorded terminal result differs from its dispatch")
            mcp_fields = result.keys() & {"mcp_output", "mcp_inline_output"}
            if mcp_fields:
                field = next(iter(mcp_fields))
                check = valid_mcp_inline_output if field == "mcp_inline_output" else valid_mcp_output
                artifact = result[field]
                if (
                    len(mcp_fields) != 1 or self.opened.get("mcp_output") != MCP_OUTPUT_VERSION or not self.step_scoped
                    or key not in self.effects or key in self.results or body.get("executed") is not True
                    or body.get("pending") is not None or result.get("success") is not True
                    or not any(call["id"] == result["call_id"] and call["name"] == result["tool_name"]
                               for call in self.steps.get(body.get("step"), {}).get("calls", ()))
                    or not check(artifact, result.get("result"))
                    or self.effects[key].get("proof") != {"mcp_contract": artifact["source_contract"]}
                ):
                    raise ValueError("MCP output does not match its settled tool result")
            if "provider_tool_usage" in body:
                tool, _ = read_tool_usage(body)
                if (not self.step_scoped or key not in self.effects or key in self.results or not any(
                    call["id"] == result["call_id"] and call["name"] == tool
                    for call in self.steps.get(body["step"], {}).get("calls", ())
                )):
                    raise ValueError("Provider tool usage has no matching effect")
            if "error_code" in result and not tool_error_summary(result):
                raise ValueError("Invalid recorded tool error code")
            if (error := result.get("error_code")) in PUBLICATION_FAILURES and (
                result.get("recovery") != error or body.get("executed") is not True
                or result.get("success") is not False or result.get("result") is not None
                or key in self.results or body.get("pending") is not None
                or result.get("tool_name") not in MUTATING_FILE_TOOLS
                or ((self.effects.get(key) or {}).get("proof") or {}).get("publication") is not True
            ):
                raise ValueError("Recovered publication has no matching single-file dispatch")
            if patch := (self.effects.get(key, {}).get("proof") or {}).get("patch_files"):
                payload = result.get("result")
                rows = payload.get("files") if isinstance(payload, dict) else None
                if (
                    result.get("tool_name") != PATCH_FILES or result.get("success") is not True
                    or key in self.results or body.get("executed") is not True or not isinstance(rows, list)
                    or len(rows) != len(patch["files"]) or any(
                        not isinstance(row, dict) or {k: v for k, v in row.items() if k != "state"} != approved
                        or row.get("state") not in ("before", "after", "diverged")
                        for row, approved in zip(rows, patch["files"], strict=True)
                    )
                    or payload.get("status") not in ("applied", "stopped")
                    or (payload["status"] == "applied" and any(row["state"] != "after" for row in rows))
                ):
                    raise ValueError("Recorded patch outcome differs from its admitted targets")
            if (operation := (self.effects.get(key, {}).get("proof") or {}).get("swarm_message")) and result.get("success"):
                from wairu.sessions.swarm_job_control import valid_steering_receipt

                decision = self.approvals[key]
                args, _, _ = self._swarm_steering(decision)
                if (key in self.results or body.get("executed") is not True or result.get("tool_name") != STEER_SWARM
                        or body.get("pending") is not None
                        or not valid_steering_receipt(result.get("result"), args, decision["swarm_message"], operation)):
                    raise ValueError("Recorded instruction result differs from its admission")
            if (job_id := (self.effects.get(key, {}).get("proof") or {}).get("process_job")) and result.get("success"):
                job = result.get("result")
                name = next(call["name"] for call in self.steps[body["step"]]["calls"] if call["id"] == result["call_id"])
                fields = {"job_id", "label", "owner"}
                swarm_launch = self._swarm_job_launch(self.approvals[key]) if name in SWARM_JOB_START_TOOLS else None
                if swarm_launch is not None:
                    fields.add("batch_id")
                if name == START_TERMINAL:
                    fields.add("terminal")
                if (key in self.results or body.get("executed") is not True or result.get("tool_name") != name
                        or body.get("pending") is not None or not isinstance(job, dict)
                        or set(job) != fields or job["job_id"] != job_id
                        or (name == START_TERMINAL and job["terminal"] != "pty")
                        or (swarm_launch is not None and (job["batch_id"] != swarm_launch.submission.batch
                                                         or job["label"] != swarm_launch.label))
                        or not isinstance(job["label"], str)
                        or job["owner"] != (self.parent or f"headless-{self.id}")):
                    raise ValueError("Recorded background job result differs from its admission")
            decision = self.approvals.get(key, {})
            review = decision.get("managed_job")
            if review is not None and result.get("success"):
                if (key in self.results or body.get("executed") is not True or body.get("pending") is not None
                        or decision.get("approved") is not True or key not in self.effects
                        or result.get("tool_name") != START_MANAGED_JOB
                        or not valid_admission(result.get("result"), review, self.parent or f"headless-{self.id}")):
                    raise ValueError("Recorded managed job result differs from its approval")
            foreground_job = (self.effects.get(key, {}).get("proof") or {}).get("foreground_job")
            if foreground_job and result.get("success"):
                payload = result.get("result")
                if (
                    key in self.results or result.get("tool_name") != FOREGROUND_TOOL or body.get("pending") is not None
                    or body.get("executed") is not True or not isinstance(payload, dict)
                ):
                    raise ValueError("Recorded foreground result differs from its job binding")
                status = payload.get("status")
                if status == "detached":
                    valid = (
                        payload.get("job_id") == foreground_job and "returncode" in payload and payload["returncode"] is None
                        and payload.get("detach_reason") in (None, "foreground_deadline")
                    )
                elif status in ("exited", "cancelled", "failed", "timed_out"):
                    valid = (
                        payload.get("job_id") == foreground_job and type(payload.get("returncode")) is int
                        and payload.get("timed_out") is (status == "timed_out")
                        and all(isinstance(payload.get(stream), str) for stream in ("stdout", "stderr"))
                    )
                else:
                    valid = (
                        "job_id" not in payload and payload.get("returncode") == -1 and payload.get("stdout") == ""
                        and payload.get("timed_out") is False and isinstance(payload.get("stderr"), str)
                        and payload["stderr"].startswith("Blocked command pattern:")
                    )
                if not valid:
                    raise ValueError("Recorded foreground result differs from its job binding")
                if "output_artifacts" in result:
                    from wairu.sessions.foreground_jobs import valid_foreground_outputs

                    if (self.opened.get("host_tool_validation") not in FOREGROUND_OUTPUT_ARTIFACT_POLICIES
                            or status not in {"exited", "cancelled", "failed", "timed_out"}
                            or not valid_foreground_outputs(foreground_job, result["output_artifacts"])):
                        raise ValueError("Recorded foreground artifacts differ from their job binding")
            if effect := (self.effects.get(key, {}).get("proof") or {}).get("program"):
                payload = result.get("result")
                if (
                    key in self.results or result.get("tool_name") != PROGRAM_TOOL or body.get("pending") is not None
                    or body.get("executed") is not True or not isinstance(payload, dict)
                    or payload.get("workflow") != effect["workflow"]
                    or type(payload.get("through_seq")) is not int or payload["through_seq"] < 1
                ):
                    raise ValueError("Coding program result differs from its workflow link")
            if offer := (self.effects.get(key, {}).get("proof") or {}).get("editor_handoff"):
                request = self.requests[key]
                if (
                    key in self.results or body.get("pending") is not None or body.get("executed") is not True
                    or not matches_editor_handoff_result(result, request["tool"], request, offer)
                ):
                    raise ValueError("Invalid recorded editor handoff result")
            if key in self.questions:
                from wairu.sessions.user_questions import (
                    BACKGROUND_QUESTION_TOOL_NAME,
                    QUESTION_FORM_TOOL_NAME,
                    QUESTION_TOOL_NAME,
                    question_feedback,
                )

                request = self.questions[key]
                resolution = self.question_resolutions.get(key)
                if "answer_window_seconds" in request:
                    name = BACKGROUND_QUESTION_TOOL_NAME
                else:
                    name = QUESTION_FORM_TOOL_NAME if "questions" in request else QUESTION_TOOL_NAME
                if (
                    not resolution or key in self.results or not body["executed"] or body["pending"] is not None
                    or result != {"tool_name": name, "call_id": result["call_id"], "success": True,
                                  "result": question_feedback(request, resolution)}
                ):
                    raise ValueError("Recorded question feedback lacks its exact resolution")
            if "shell_completion" in body:
                from wairu.sessions.foreground_jobs import FOREGROUND_EXIT_STATES

                payload = result.get("result")
                if (
                    not self.step_scoped or key in self.results or key not in self.effect_sequences
                    or body["shell_completion"] != self.effect_sequences[key]
                    or self.approvals.get(key, {}).get("approved") is not True
                    or not any(
                        call["id"] == result["call_id"] and call["name"] == "run_command"
                        for call in self.steps.get(body["step"], {}).get("calls", ())
                    )
                    or body.get("executed") is not True or body.get("pending") is not None
                    or result.get("tool_name") != "run_command" or result.get("success") is not True
                    or not isinstance(payload, dict) or type(payload.get("returncode")) is not int
                    or type(payload.get("timed_out")) is not bool
                    or not all(isinstance(payload.get(stream), str) for stream in ("stdout", "stderr"))
                    or (foreground_job and payload.get("status") not in FOREGROUND_EXIT_STATES)
                ):
                    raise ValueError("Invalid recorded shell completion")
            if "resource_usage" in body and (
                "shell_completion" not in body or not valid_resource_usage(body["resource_usage"])
            ):
                raise ValueError("Invalid recorded shell resource usage")
            spec_digest = (self.effects.get(key, {}).get("proof") or {}).get("spec_verifier_item_sha256")
            if ("spec_verifier_item_sha256" in body or (spec_digest is not None and "shell_completion" in body)) and (
                spec_digest is None or body.get("spec_verifier_item_sha256") != spec_digest
                or "shell_completion" not in body or "spec_check_inputs" not in body
            ):
                raise ValueError("A supervised spec verifier requires its bound execution-time observations")
            if "spec_tasks_sha256" in body:
                from wairu.spec_verification import task_file_paths, valid_task_digest

                item = self.opened.get("spec_workflow_scope", {}).get("verification_item")
                if ("shell_completion" not in body or (foreground_job and spec_digest is None)
                        or not item or not task_file_paths(item)
                        or not valid_task_digest(body["spec_tasks_sha256"])):
                    raise ValueError("Spec task evidence needs a settled local verifier receipt")
            if "spec_check_inputs" in body:
                from wairu.spec_verification import valid_spec_input_observations

                item = self.opened.get("spec_workflow_scope", {}).get("verification_item", {})
                inputs = body["spec_check_inputs"]
                if ("shell_completion" not in body or (foreground_job and spec_digest is None)
                        or "inputs" not in item or not valid_spec_input_observations(inputs)):
                    raise ValueError("Spec input evidence needs a settled local verifier receipt")
            if (result.get("tool_name") == "run_command" and isinstance(payload := result.get("result"), dict)
                    and "captured_test_counts" in payload):
                from wairu.sessions.test_output import valid_captured_test_counts

                if (
                    self.opened.get("host_tool_validation") not in CAPTURED_TEST_COUNTS_POLICIES
                    or key in self.results or body.get("executed") is not True or body.get("pending") is not None
                    or result.get("tool_name") != "run_command" or result.get("success") is not True
                    or ("shell_completion" not in body and (not foreground_job or payload.get("status") != "exited"))
                    or payload.get("timed_out") is not False
                    or not valid_captured_test_counts(
                        payload["captured_test_counts"],
                        test_policy=shell_test_summary_policy(self.opened.get("host_tool_validation")),
                    )
                ):
                    raise ValueError("Captured test counts lack a settled native shell result")
            if (result.get("tool_name") == "run_command" and isinstance(payload := result.get("result"), dict)
                    and "compiler_locations" in payload):
                from wairu.sessions.compiler_feedback import valid_compiler_locations

                if (
                    self.opened.get("host_tool_validation") not in COMPILER_ERROR_LOCATIONS_POLICIES
                    or key in self.results or body.get("executed") is not True or body.get("pending") is not None
                    or result.get("success") is not True
                    or ("shell_completion" not in body and (not foreground_job or payload.get("status") != "exited"))
                    or payload.get("timed_out") is not False
                    or type(payload.get("returncode")) is not int or payload["returncode"] <= 0
                    or not valid_compiler_locations(payload["compiler_locations"])
                ):
                    raise ValueError("Compiler error locations lack a settled failed native shell result")
            if isinstance(payload := result.get("result"), dict) and "python_failure_sites" in payload:
                from wairu.sessions.python_failure_sites import observes_python_verifier, valid_python_failure_sites

                call = next((row for row in self.steps[body["step"]]["calls"] if row["id"] == result["call_id"]), None)
                if (
                    call is None or not observes_python_verifier(self, body["step"], call)
                    or ("shell_completion" not in body and (
                        not foreground_job or payload.get("status") != "exited"
                        or body.get("executed") is not True or result.get("success") is not True
                        or body.get("pending") is not None or key in self.results
                    ))
                    or payload.get("timed_out") is not False
                    or type(payload.get("returncode")) is not int or payload["returncode"] <= 0
                    or not valid_python_failure_sites(payload["python_failure_sites"])
                ):
                    raise ValueError("Python failure sites lack a settled failed native verifier result")
            if isinstance(payload := result.get("result"), dict) and "pytest_failed_cases" in payload:
                from wairu.sessions.pytest_output import observes_pytest_verifier_cases
                from wairu.sessions.repair_progress import pytest_observation

                call = next((row for row in self.steps[body["step"]]["calls"] if row["id"] == result["call_id"]), None)
                observation = pytest_observation(result, include_cases=True)
                if (call is None or not observes_pytest_verifier_cases(self, body["step"], call)
                        or body.get("executed") is not True or body.get("pending") is not None or key in self.results
                        or ("shell_completion" not in body and (not foreground_job or payload.get("status") != "exited"))
                        or payload.get("returncode") != 1 or not observation or "failed_cases" not in observation):
                    raise ValueError("Pytest case identities require a settled failed native verifier result")
            if isinstance(payload := result.get("result"), dict) and "repair_regression" in payload:
                from wairu.sessions.repair_progress import repair_regression

                call = next((row for row in self.steps[body["step"]]["calls"] if row["id"] == result["call_id"]), None)
                if ("shell_completion" not in body or call is None or payload["repair_regression"] is None
                        or payload["repair_regression"] != repair_regression(self, body["step"], call, payload)):
                    raise ValueError("Repair regression lacks matching settled verifier and edit evidence")
            if (result.get("tool_name") == "run_command" and isinstance(payload := result.get("result"), dict)
                    and "pytest_failure_details" in payload):
                from wairu.sessions.pytest_output import valid_pytest_failure_details

                if (
                    self.opened.get("host_tool_validation") not in PYTEST_FAILURE_DETAILS_POLICIES
                    or key in self.results or body.get("executed") is not True or body.get("pending") is not None
                    or result.get("success") is not True
                    or ("shell_completion" not in body and (not foreground_job or payload.get("status") != "exited"))
                    or payload.get("timed_out") is not False
                    or type(payload.get("returncode")) is not int or payload["returncode"] not in (1, 2)
                    or not valid_pytest_failure_details(payload["pytest_failure_details"])
                ):
                    raise ValueError("Pytest failure details lack a settled failed native shell result")
            if (result.get("tool_name") == "run_command" and isinstance(payload := result.get("result"), dict)
                    and "pytest_collection_fingerprints" in payload):
                from wairu.sessions.pytest_output import valid_pytest_output_fingerprints

                if (
                    self.opened.get("repeated_tool_failure") not in (
                        RETAINED_PYTEST_COLLECTION_FAILURE_POLICY, PYTEST_TARGET_FAILURE_POLICY,
                    )
                    or key in self.results or body.get("executed") is not True or body.get("pending") is not None
                    or result.get("success") is not True
                    or ("shell_completion" not in body and (not foreground_job or payload.get("status") != "exited"))
                    or payload.get("timed_out") is not False
                    or type(payload.get("returncode")) is not int or payload["returncode"] != 2
                    or not valid_pytest_output_fingerprints(payload["pytest_collection_fingerprints"], result.get("output_artifacts"))
                ):
                    raise ValueError("Pytest collection fingerprints lack complete retained native shell output")
            if (result.get("tool_name") == "run_command" and isinstance(payload := result.get("result"), dict)
                    and "pytest_target_failure" in payload):
                from wairu.sessions.pytest_output import valid_pytest_target_failure

                if (
                    self.opened.get("repeated_tool_failure") != PYTEST_TARGET_FAILURE_POLICY
                    or key in self.results or body.get("executed") is not True or body.get("pending") is not None
                    or result.get("success") is not True
                    or ("shell_completion" not in body and (not foreground_job or payload.get("status") != "exited"))
                    or payload.get("timed_out") is not False
                    or type(payload.get("returncode")) is not int or payload["returncode"] != 4
                    or not valid_pytest_target_failure(payload["pytest_target_failure"], result.get("output_artifacts"))
                ):
                    raise ValueError("Pytest target diagnosis lacks a settled native shell result with exit 4")
            if "local_shell_workspace" in body and (
                body["local_shell_workspace"] != self.workspace or "shell_completion" not in body
                or self.stream_category != "coding" or not saved_commands_enabled(self.coding_rolling_policy)
                or "recovery" in result or not ("local_shell" in proof or foreground_job)
                or (foreground_job and result["result"].get("job_id") != foreground_job)
            ):
                raise ValueError("Invalid recorded local shell workspace")
            if target := body.get("file_instruction_target"):
                if (
                    not self.tracks_file_instructions or not isinstance(target, str)
                    or not body.get("executed") or not result.get("success")
                    or result["result"].get("path") != target or key in self.file_instruction_targets
                ):
                    raise ValueError("Invalid workspace instruction target")
                self.file_instruction_targets[key] = {
                    "path": target, "step": body["step"], "call_id": result["call_id"],
                    "tool": result["tool_name"], "sequence": sequence,
                }
            self.results[key] = {**body, "sequence": sequence} if "shell_completion" in body else body
            self.result_sequences[key] = sequence
            if page := observe_saved_text_page(self, body, sequence):
                self.saved_text_pages[key] = page
        elif kind == "instructions.activated" and self.tracks_file_instructions:
            key = self.call_key(body["step"], body["call_id"])
            target = self.file_instruction_targets.get(key)
            capture = body["capture"]
            if (
                not target or target["sequence"] != body["result_sequence"] or key in self.instruction_activations
                or self.inflight is not None or capture["root"] != self.opened["workspace_instructions"]["root"]
                or capture["version"] != 1 or not capture["scanned"]
                or not isinstance(capture["text"], str) or not isinstance(capture["sources"], list)
            ):
                raise ValueError("Invalid workspace instruction activation")
            self.instruction_activations[key] = {**body, "sequence": sequence}
            self.instruction_sequence = sequence
        elif kind == "tools.stalled":
            step = body.get("step")
            if (type(step) is not int or step < 1 or self.tool_stall
                    or self.inflight is not None or step != max(self.steps, default=-1)
                    or ("cycle_length" in body and type(body["cycle_length"]) is not int)
                    or self.tool_stall_evidence(step) != body):
                raise ValueError("Invalid repeated tool round receipt")
            self.tool_stall = {**body, "sequence": sequence}
        elif kind == "turn.closed":
            self._validate_close(body, sequence)
            self.closed = body
        elif kind == "turn.paused" and self.opened.get("headless_pause"):
            if (self.closed or self.cancelled or self.paused or set(body) != {"command_id", "at"}
                    or not _valid_identifier(body["command_id"]) or type(body["at"]) is not int
                    or not 0 < body["at"] < sequence):
                raise ValueError("Invalid recorded turn pause")
            self.paused = {**body, "sequence": sequence}
        elif kind == "turn.resumed" and self.opened.get("headless_pause"):
            if (self.closed or self.cancelled or not self.paused or set(body) != {"command_id", "pause_seq"}
                    or type(body["pause_seq"]) is not int or body["pause_seq"] != self.paused["sequence"]
                    or body["command_id"] != self.paused["command_id"]):
                raise ValueError("Invalid recorded turn continuation")
            self.paused = None
        elif kind == "turn.cancelled" and self.cancellation_enabled:
            if (
                self.closed or self.cancelled or self.archive_request
                or set(body) != {"command_id", "at"}
                or not _valid_identifier(body["command_id"])
                or type(body["at"]) is not int or not 0 < body["at"] < sequence
            ):
                raise ValueError("Invalid turn cancellation receipt")
            self.cancelled = {**body, "sequence": sequence}
        elif kind == "archive.requested" and self.interactive:
            if "provider_not_sent" in body:
                proof = body["provider_not_sent"]
                attempt = self.provider_attempt or {}
                pending = self.pending_provider_retry
                step = pending["step"] if pending else self.inflight
                if (
                    not isinstance(proof, dict) or proof.keys() != {"step", "attempt_sequence", "source"}
                    or type(proof["step"]) is not int or proof["step"] != step or proof["step"] != attempt.get("step")
                    or type(proof["attempt_sequence"]) is not int or proof["attempt_sequence"] != attempt.get("sequence")
                    or proof["source"] not in PROVIDER_NO_SEND_SOURCES
                    or (pending is not None and proof["source"] != pending.get("source"))
                ):
                    raise ValueError("Invalid archive provider dispatch proof")
            self.archive_request = body
            self.pending_provider_retry = None
        elif kind == "turn.archived" and self.interactive:
            self.archived = body
        elif kind in {"session_hook.started", "session_hook.settled"}:
            self.session_hook = kind
        else:
            raise ValueError("Unknown required coding turn transition")

    def _apply_tool_hook(self, kind: str, body: dict[str, Any], sequence: int) -> None:
        from wairu.sessions.hooks import valid_hook_outcome

        step, phase, call_id = body.get("step"), body.get("phase"), body.get("call_id")
        if (
            self.stream_category != "coding" or not self.step_scoped or self.planning
            or self.closed or self.cancelled or self.paused or self.inflight is not None
            or type(step) is not int or step < 0 or step != max(self.steps, default=-1)
            or phase not in ("pre_tool", "post_tool") or not isinstance(call_id, str)
            or not any(call["id"] == call_id for call in self.steps[step]["calls"])
        ):
            raise ValueError("Invalid coding tool hook binding")
        key = self.call_key(step, call_id)
        coordinate = key, phase
        binding = {"step", "call_id", "phase"}
        if kind == "tool_hook.started":
            source = body.get("source_sequence")
            if phase == "pre_tool":
                matched = key not in self.results and source == self.effect_sequences.get(key)
            else:
                result = self.results.get(key, {})
                matched = (
                    result.get("executed") is True and result.get("pending") is None
                    and source == self.result_sequences.get(key)
                )
            if (
                body.keys() != binding | {"source_sequence"} or type(source) is not int
                or not matched or coordinate in self.tool_hooks
            ):
                raise ValueError("Invalid coding tool hook start")
            self.tool_hooks[coordinate] = {"phase": phase, "state": "unconfirmed", "started_sequence": sequence,
                                           "source_sequence": source}
            return
        started = self.tool_hooks.get(coordinate, {})
        if (
            body.keys() != binding | {"started_sequence", "outcome"}
            or type(body["started_sequence"]) is not int or body["started_sequence"] != started.get("started_sequence")
            or started["state"] != "unconfirmed" or (phase == "pre_tool" and key in self.results)
            or not valid_hook_outcome(phase, body["outcome"])
        ):
            raise ValueError("Invalid coding tool hook settlement")
        started.update(body["outcome"], settled_sequence=sequence)

    def has_step_input(self, step: int) -> bool:
        return bool(self.steering_steps.get(step))

    def failed_tool_round(self, step: int, *, mixed=False) -> str | None:
        calls = self.steps.get(step, {}).get("calls", [])
        results = []
        read_proofs = []
        for call in calls:
            key = self.call_key(step, call["id"])
            settled = self.results.get(key)
            if settled is None:
                return None
            results.append(settled["result"])
            if mixed:
                read_proofs.append(settled.get("executed") is True
                                   and self.effects.get(key, {}).get("proof") == {"local_read": True})
        policy = self.opened.get("repeated_tool_failure", REPEATED_TOOL_FAILURE_POLICY)
        if mixed:
            return mixed_failed_tool_round(calls, results, read_proofs, policy=policy)
        return failed_tool_round(calls, results, policy=policy)

    def _unchanged_read_round(self, step: int, *, order_independent=False) -> str | None:
        calls = self.steps.get(step, {}).get("calls", ())
        results = []
        for call in calls:
            key = self.call_key(step, call["id"])
            saved = self.results.get(key, {})
            if saved.get("executed") is not True or self.effects.get(key, {}).get("proof") != {"local_read": True}:
                return None
            results.append(saved["result"])
        return local_read_round(calls, results, order_independent=order_independent)

    def active_read_edit_reservation(self, step):
        if not self.read_edit_recovery:
            return None
        original = self.read_edit_recovery["step"]
        if step != original and not (
            self.opened.get(LAST_EDIT_GROUP_RETRY) and self.read_edit_recovery.get("reason") == LAST_EDIT_GROUP_BEFORE_VERIFIER
            and step == original + 1 == self.boundary_argument_repair_step
        ):
            return None
        if self.read_edit_refresh:
            return refreshed_edit_reservation(self.read_edit_recovery, self.read_edit_refresh["sources"])
        return self.read_edit_recovery

    def read_edit_refresh_sequence(self, step):
        if self.read_edit_refresh and self.active_read_edit_reservation(step):
            return self.read_edit_refresh["sequence"]
        return None

    def read_edit_recovery_candidate(self, step: object) -> dict | None:
        if (self.read_edit_recovery is not None or self.tool_stall or self.inflight is not None
                or self.closed is not None or self.cancelled or self.paused or self.archived
                or type(step) is not int or not 1 <= step < self.ordinary_tool_round_limit
                or step != max(self.steps, default=-1) + 1 or step in self.checkpoints
                or self.check_reminder_step is not None or self.check_finish is not None
                or self.has_step_input(step - 1)):
            return None
        if ((limit := self.opened.get(LAST_EDIT_SOURCE_BYTES)) and self.check_round_reserved
                and step == self.ordinary_tool_round_limit - 1):
            calls = self.steps[step - 1]["calls"]
            if calls and all(self.call_key(step - 1, call["id"]) in self.results for call in calls):
                report = required_edits_report(self, through_step=step - 1)
                missing = report["missing"] if report else []
                if len(missing) == 1 and (source := last_edit_source(self, step, missing[0], limit)):
                    return {"step": step, "reason": LAST_EDIT_BEFORE_VERIFIER, **source[0]}
                if (2 <= len(missing) <= self.opened.get(LAST_EDIT_GROUP_LIMIT, 1)
                        and (group := last_edit_group_source(self, step, missing, limit))):
                    return {"step": step, "reason": LAST_EDIT_GROUP_BEFORE_VERIFIER, "targets": group[0]}
        if (self.opened.get("focus_required_edit_after_repeated_reads") is not True
                or step < 2 or self.has_step_input(step - 2)):
            return None
        context = self._read_cycle_context.get(step - 1)
        if context is None or context != self._read_cycle_context.get(step - 2):
            return None
        fingerprint = self._unchanged_read_round(step - 1, order_independent=True)
        if not fingerprint or fingerprint != self._unchanged_read_round(step - 2, order_independent=True):
            return None
        if target := read_edit_recovery_target(self, step - 1):
            return {"step": step, "read_sha256": fingerprint, **target}
        return None

    def tool_stall_evidence(self, step: int) -> dict | None:
        """Prove a stop from settled results, preserving each turn's admitted policy."""
        policy = self.opened.get("repeated_tool_failure")
        if policy not in REPEATED_TOOL_FAILURE_POLICIES or step < 1 or self.has_step_input(step):
            return None
        if (failure := self.failed_tool_round(step)) and failure == self.failed_tool_round(step - 1):
            return {"step": step, "sha256": failure}
        if policy in CONTEXTUAL_READ_CYCLE_POLICIES and self.repeatable_file_reads:
            context = self._read_cycle_context.get(step)
            legacy_notice_boundary = policy not in FAILURE_CYCLE_POLICIES
            if (policy in MIXED_TOOL_FAILURE_POLICIES and context is not None
                    and self._read_cycle_context.get(step - 1) == context
                    and (not legacy_notice_boundary or "review_notice_cursor" not in self.steps[step])
                    and (mixed := self.failed_tool_round(step, mixed=True))
                    and mixed == self.failed_tool_round(step - 1, mixed=True)):
                return {"step": step, "sha256": mixed, "reason": TOOL_MIXED_STALLED}
            rounds = []
            for number in range(step, max(-1, step - 6), -1):
                if context is None or self._read_cycle_context.get(number) != context:
                    break
                if not (digest := self._unchanged_read_round(number, order_independent=True)):
                    break
                rounds.append(digest)
                if self.has_step_input(number) or (legacy_notice_boundary and "review_notice_cursor" in self.steps[number]):
                    break
            if stop := repeated_local_reads(step, rounds[::-1]):
                return stop
            if policy in FAILURE_CYCLE_POLICIES and context is not None and step >= 3:
                return self._failure_cycle_evidence(step, context)
            return None
        if (policy < UNCHANGED_READ_TOOL_FAILURE_POLICY or self.stream_category != "coding"
                or not self.repeatable_file_reads or step < 2 or self.has_step_input(step - 1)
                or any("review_notice_cursor" in self.steps.get(number, {}) for number in (step - 1, step))):
            return None
        read = self._unchanged_read_round(step)
        if read and read == self._unchanged_read_round(step - 1) == self._unchanged_read_round(step - 2):
            return {"step": step, "sha256": read, "reason": TOOL_READ_STALLED}
        if policy == ORDERED_READ_CYCLE_POLICY:
            return self._read_cycle_evidence(step)
        return None

    def _failure_cycle_evidence(self, step, context):
        rounds = []
        for number in range(step, max(-1, step - 6), -1):
            if self._read_cycle_context.get(number) != context:
                break
            proposal = self.steps[number]
            calls = proposal["calls"]
            settled = [self.results.get(self.call_key(number, call["id"])) for call in calls]
            if any(row is None or row.get("pending") for row in settled):
                break
            read = self._unchanged_read_round(number, order_independent=True)
            candidate = cycle_round(
                calls, [row["result"] for row in settled], read=read,
                failure=None if read else self.failed_tool_round(number),
                mixed=None if read else self.failed_tool_round(number, mixed=True),
            )
            if candidate is None:
                break
            rounds.append(candidate)
            if self.has_step_input(number):
                break
        return repeated_failure_cycle(step, rounds[::-1])

    def _read_cycle_evidence(self, step: int) -> dict | None:
        context = self._read_cycle_context.get(step)
        if context is None:
            return None
        for length in (2, 3):
            first = step + 1 - 2 * length
            if first < 0 or self._read_cycle_context.get(first) != context:
                continue
            if any(
                self.has_step_input(number) or "review_notice_cursor" in self.steps.get(number, {})
                or self._read_cycle_context.get(number) != context
                for number in range(first + 1, step + 1)
            ):
                continue
            rounds = [self._unchanged_read_round(number) for number in range(first, step + 1)]
            cycle = rounds[:length]
            if None not in rounds and len(set(cycle)) > 1 and cycle == rounds[length:]:
                return {"step": step, "sha256": contract_digest({"read_cycle": cycle}),
                        "reason": TOOL_READ_CYCLE_STALLED, "cycle_length": length}
        return None

    def check_structured_answer(self, step) -> AnswerCheck:
        if self.structured_reports_output_limit and output_limited_answer(step):
            return AnswerCheck(OUTPUT_LIMIT_REASON)
        response = step["text"]
        if self.findings_repairs and type(step.get("step")) is int:
            from wairu.sessions.turn_findings import corrected_findings_answer

            response = corrected_findings_answer(self, step["step"], response)
        return self.response_schema.check(response)

    def _validate_close(self, body, sequence):
        if self.cancelled:
            raise ValueError("A cancelled turn cannot settle a final response")
        if self.check_reminder_step is not None and self.check_reminder_step not in self.steps:
            raise ValueError("The required-check reminder has no settled reply")
        if self.edit_reminder_step is not None and self.edit_reminder_step not in self.steps:
            raise ValueError("The required-edit reminder has no settled reply")
        if self.checkpoints.keys() - self.steps.keys():
            raise ValueError("The early verification checkpoint has no settled reply")
        if self.check_finish is not None and self.check_finish["step"] not in self.steps:
            raise ValueError("Verification synthesis has no settled reply")
        if self.steps.get(max(self.steps, default=-1), {}).get("retry_truncated_tool_stream"):
            raise ValueError("The native tool cutoff recovery has no settled reply")
        self._check_question_boundary(body)
        if self.response_schema:
            self._check_structured_result(body)
        observations = body.get("required_check_final_inputs")
        if "required_check_final_inputs" in body and not isinstance(observations, list):
            raise ValueError("Closing verifier observations must be a list")
        check = validate_final_check_edits(self, required_check_report(self), observations)
        if body.get("required_check") != check:
            raise ValueError("The required check outcome differs from its shell receipt")
        if not valid_required_edit_completion(self, body):
            raise ValueError("The required edits differ from the settled file receipts or closing observations")
        if "spec_workflow_scope" in self.opened or "spec_verification" in body:
            from wairu.spec_verification import valid_spec_completion

            if not valid_spec_completion(self, body.get("required_check"), body.get("spec_verification")):
                raise ValueError("The spec completion verdict differs from its input evidence")
        final_step = self.steps.get(max(self.steps, default=-1), {})
        last = final_step.get("tool_rejection")
        post_rejection_check = check_follows_rejected_proposal(self, self.check_reminder_step)
        expected_stop = (
            self.tool_stall.get("reason", TOOL_STALLED) if self.tool_stall
            else TOOL_REJECTED if last or post_rejection_check else None
        )
        if "darwin_argument_stop_at" in body:
            from wairu.sessions.swarm_darwin import validate_darwin_argument_stop

            validate_darwin_argument_stop(self, body)
            expected_stop = TOOL_REJECTED
        checked_read_stall = "finding_report_after_read_stall" in body
        if checked_read_stall:
            if (self.stream_category != "swarm-turn"
                    or self.opened.get("version") != READ_STALL_FINDINGS_WORKER_TURN_VERSION):
                raise ValueError("Read-stall findings require an admitted reviewer")
            # RecordedWorkerTurn has verified the canonical report against its saved synthesis.
            expected_stop = None
        if self.workflow_review_source_changed():
            expected_stop = WORKFLOW_REVIEW_REVISION_CHANGED
            if body.get("response") != WORKFLOW_REVIEW_REVISION_NOTICE:
                raise ValueError("The closed response differs from the approved source diagnostic")
        empty = empty_tool_synthesis(final_step, self.empty_synthesis_limit, recognize_cutoff=self.recognizes_empty_cutoff)
        if not expected_stop and empty:
            redraft = self.final_redraft
            if not redraft or redraft[0] > final_step["step"] or body.get("response") != EMPTY_SYNTHESIS_NOTICE:
                raise ValueError("The closing synthesis lacks its recorded redraft or empty-answer diagnostic")
            expected_stop = TOOL_SYNTHESIS_EMPTY
        if body.get("tool_stop") != expected_stop or (last and last["repair"]):
            raise ValueError("The closed result differs from the tool failure receipt")
        if "local_tool_stop_at" in body and (
            type(body["local_tool_stop_at"]) is not int or body["local_tool_stop_at"] != self.local_stall_at
        ):
            raise ValueError("A local closure requires the exact repeated failure receipt and no later model attempt")
        if self.local_stall_at is not None and "local_tool_stop_at" not in body:
            raise ValueError("Missing local tool stop closure evidence")
        final = final_step.get("stream_finish_reason") or final_step.get("buffered_finish_reason")
        truncated_tools = self.truncated_tool_stream
        if body.get("truncated_tool_stream") is not (True if truncated_tools else None):
            raise ValueError("The closed result differs from the recorded tool cutoff")
        report_output_limit = not expected_stop or (
            post_rejection_check and last is None and not empty
        )
        structured_cutoff = (self.structured_reports_output_limit
                             and (body.get("response_validation") or {}).get("reason") == OUTPUT_LIMIT_REASON)
        host_report = self.stream_category == "swarm-turn" and body.get("darwin_verified_draft_stop") is True
        lite_host_report = self.stream_category == "swarm-turn" and body.get("lite_verified_draft_cutoff") is True
        truncated = not lite_host_report and (truncated_tools or structured_cutoff or (
            self.reports_output_limit and report_output_limit and final != "stop" and not host_report
            and any(map(output_limited_answer, self.steps.values()))
        ))
        if body.get("output_truncated") is not (True if truncated else None):
            raise ValueError("The closed result differs from the saved output limit")
        reached = body.get("tool_round_limit_reached")
        if (reached is not None and type(reached) is not int) or reached != self.tool_round_limit_reached:
            raise ValueError("The closed result differs from the recorded tool round limit")
        marker = verified_completion_evidence(self) if check and check["status"] == "passed" else None
        saved_marker = body.get("verified_completion")
        if saved_marker is not None and (truncated
                or (body.get("response_validation") or {}).get("reason") is not None):
            raise ValueError("A verified recovery marker requires a valid untruncated outcome")
        if saved_marker is not None and saved_marker != marker:
            raise ValueError("The verified recovery marker differs from its recomputed evidence")
        if self.tool_stall and not (self.response_schema or checked_read_stall):
            expose = saved_marker is not None and marker is not None
            expected = stalled_tool_response(expected_stop, final_step.get("text", ""), expose_text=expose)
            if expose:
                from wairu.repl.session import clean_assistant_text
                expected = clean_assistant_text(expected)
            if body.get("response") != expected:
                raise ValueError("The closed response differs from the tool stall outcome")
        if "required_findings" in self.opened or "required_findings" in body:
            from wairu.sessions.turn_findings import valid_closed_findings

            if not valid_closed_findings(self, body, sequence - 1):
                raise ValueError("The findings verdict differs from the recorded contract and response")
        if self.findings_repairs and not (self.response_schema or expected_stop or truncated):
            from wairu.repl.session import clean_assistant_text
            from wairu.sessions.turn_findings import corrected_findings_answer

            raw = clean_assistant_text(final_step["text"].strip())
            if body.get("response") != corrected_findings_answer(self, final_step["step"], raw):
                raise ValueError("The closed response differs from the recorded findings correction")
        if "findings_repair_limit" in self.opened:
            count = body.get("findings_repair_attempts")
            if type(count) is not int or count != len(self.findings_repairs) or self.findings_repairs.keys() - self.steps.keys():
                raise ValueError("The terminal answer has unfinished findings corrections")
        elif "findings_repair_attempts" in body:
            raise ValueError("Unexpected findings repair attempts")

    def _check_structured_result(self, body):
        previous = self.steps[max(self.steps)] if self.steps else {}
        metadata = body.get("response_validation")
        if not isinstance(metadata, dict):
            raise ValueError("Missing structured response validation")
        if self.inflight is not None:
            raise ValueError("The structured output has an unfinished model step")
        if self.response_repair:
            repair_step = self.response_repair["step"]
            if repair_step not in self.steps or any(
                not self.has_step_input(step) and step not in self.findings_repairs
                for step in range(repair_step + 1, previous["step"] + 1)
            ):
                raise ValueError("The structured output has an unfinished model step")
        if any(self.call_key(step, call["id"]) not in self.results
               for step, entry in self.steps.items() for call in entry["calls"]):
            raise ValueError("The structured output has an unfinished tool call")
        if metadata.get("reason") == "moderation_blocked":
            check = AnswerCheck("moderation_blocked")
        elif previous.get("tool_rejection") or check_follows_rejected_proposal(self, self.check_reminder_step):
            check = AnswerCheck("tool_proposal_rejected")
        elif previous.get("unexpected_response_tool_call"):
            check = AnswerCheck("unexpected_tool_call")
        elif previous and not previous["calls"]:
            check = self.check_structured_answer(previous)
            if check.reason is not None and self.response_repair is None:
                raise ValueError("The structured output requires its one repair opportunity")
        else:
            raise ValueError("The structured output lacks a settled answer")
        keys = ("response", "structured_response", "response_validation")
        projected = {key: body[key] for key in keys if key in body}
        if contract_digest(projected) != contract_digest(self.response_schema.result(check, bool(self.response_repair))):
            raise ValueError("The closing structured answer disagrees with its recorded schema")

    def _check_question_boundary(self, body):
        expected = self.question_markers
        fields = {key: body[key] for key in ("interactive_questions", "headless_questions", "question_version") if key in body}
        if fields != expected or any(type(value) is not type(expected[key]) for key, value in fields.items()):
            raise ValueError("Recorded question profile changed")
        if self.questions_enabled:
            if self.questions.keys() - self.results.keys():
                raise ValueError("Recorded questions require a settled interaction before advancing")

    def _apply_question(self, body, sequence, prefix):
        from wairu.sessions.user_questions import (
            question_event_prefix,
            question_request,
            question_spec,
        )

        key = self.call_key(body.get("step"), body.get("call_id"))
        step = body["step"]
        calls = self.steps.get(step, {}).get("calls", [])
        stamp = body.get("opened_at_ms")
        form, background = prefix == "question.form", prefix == "question.background"
        if (
            not self.questions_enabled or (form and not self.question_forms)
            or (background and not self.background_questions)
            or self.closed or self.cancelled or self.archive_request
            or step != max(self.steps, default=-1) or self.inflight is not None
            or len(calls) != 1 or calls[0]["id"] != body["call_id"]
            or question_event_prefix(calls[0]["name"]) != prefix
            or key in self.questions or key in self.results or key in self.effects
            or type(stamp) is not int or stamp < 0
            or body != question_request(self.id, step, calls[0],
                                        question_spec(calls[0]["arguments"], form=form, background=background), stamp)
        ):
            raise ValueError("Invalid recorded question request")
        self.questions[key] = {**body, "sequence": sequence}

    def _apply_question_resolution(self, body, sequence, prefix):
        from wairu.sessions.user_questions import validate_answer

        key = self.call_key(body.get("step"), body.get("call_id"))
        request = self.questions.get(key)
        state, stamp = body.get("state"), body.get("resolved_at_ms")
        background = prefix == "question.background"
        fields = {"question_id", "step", "call_id", "at", "state", "resolved_at_ms"}
        if state == "answered":
            fields.update(("answer", "command_id"))
        if state == "pending":
            fields.add("answer_deadline_ms")
        if (
            not request or ("questions" in request) != (prefix != "question")
            or background != ("answer_window_seconds" in request)
            or key in self.question_resolutions or self.closed or self.cancelled or self.archive_request
            or set(body) != fields or state not in ("answered", "expired", "pending")
            or body["question_id"] != request["question_id"] or body["at"] != request["sequence"]
            or type(stamp) is not int or stamp < request["opened_at_ms"]
            or (state != "answered") != (stamp >= request["deadline_ms"])
        ):
            raise ValueError("Invalid recorded question resolution")
        if state == "pending" and (
            not background or body["answer_deadline_ms"] != request["deadline_ms"] + request["answer_window_seconds"] * 1000
            or stamp >= body["answer_deadline_ms"]
        ):
            raise ValueError("Invalid recorded background answer window")
        if state == "expired" and background and stamp < request["deadline_ms"] + request["answer_window_seconds"] * 1000:
            raise ValueError("The recorded background window had time remaining")
        if state == "answered":
            if not _valid_identifier(body["command_id"]):
                raise ValueError("Invalid question answer command ID")
            validate_answer(request, body["answer"])
        self.question_resolutions[key] = {**body, "sequence": sequence}

    def load(self) -> None:
        # Interactive resume first reads the admission, then reloads under the
        # coordinator lease. Rebuild from the journal on both reads.
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            self.load_in(db)

    def load_in(self, db, *, through: int | None = None) -> None:
        """Project the turn within an existing read snapshot."""
        self._reset_projection()
        options = {"through": through} if through is not None else {}
        for event in self.journal.replay_in(db, self.workspace, self.category, self.id, **options):
            kind, body, sequence = event["kind"], event["body"], event["seq"]
            restored = 0
            if kind == WORKER_COMPACTION_EVENT and (roster := inherited_saved_text_roster(self.rolling_cut, body)) is not None:
                # Earlier hosts could append this event before live validation failed.
                # Rebuild the derived roster while keeping the journal event intact.
                restored = len(roster) - len(body["saved_text_reads"])
                body = {**body, "saved_text_reads": roster}
            if kind == "attempt.started" and {"summary_source_retirement", "summary_source_snapshot"} & body.keys():
                from wairu.sessions.summary_source_retirement import verify_summary_receipts

                verify_summary_receipts(db, self, body.get("summary_source_retirement"), body.get("summary_source_snapshot"))
            if kind == "attempt.started" and ("prior_live_source_retirement" in body or body.get("worktree_retry_sources")):
                from wairu.sessions.prior_live_sources import verify_prior_source_evidence

                verify_prior_source_evidence(db, self, body)
            if kind == "attempt.buffered_unsent_retry" and body.get("transport_scope") != self._unsent_scope_in(
                db, self.provider_attempt or {}, certified=body.get("certified") is True,
            ):
                raise ValueError("The unsent retry no longer matches its original provider observation")
            self._apply(kind, body, sequence)
            if restored:
                self.restored_saved_text_reads[sequence] = restored
            self.tail = sequence
        if not self.opened:
            raise ValueError("Missing coding turn admission")
        if provenance := self.opened.get("background_reply"):
            from wairu.sessions.background_questions import verify_background_followup

            verify_background_followup(db, self.workspace, self.opened["parent_session"], self.id,
                                       self.opened["display_prompt"], provenance)

    def _rolling_event_error(self, kind: str, body: dict[str, Any]) -> str | None:
        """Pure structural validation shared by append-time checks and replay."""
        fallback = kind in ROLLING_TOKENIZER_FALLBACK_EVENTS
        worker = kind in (WORKER_COMPACTION_EVENT, WORKER_COMPACTION_SKIPPED, WORKER_TOKENIZER_FALLBACK_EVENT)
        interactive = kind in (INTERACTIVE_COMPACTION_EVENT, INTERACTIVE_COMPACTION_SKIPPED, INTERACTIVE_TOKENIZER_FALLBACK_EVENT)
        skipped = kind in ROLLING_SKIP_EVENTS
        policy = (worker_rolling_policy(self.opened) if worker else
                  self.opened.get("interactive_compaction" if interactive else "headless_compaction"))
        step = body.get("step")
        prior = self.steps.get(step - 1) if type(step) is int else None
        if (
            worker != (self.stream_category == "swarm-turn") or (worker and self.context_pressure is None)
            or not policy or not prior or self.inflight is not None or self.closed or self.cancelled
            or not rolling_after_context_retry(self, step, interactive=interactive, worker=worker)
            or (self.provider_attempt or {}).get("step", -1) >= step
            or (self.rolling_cut or {}).get("step", -1) >= step
            or ((interactive or skipped) and (self.rolling_skip or {}).get("step", -1) >= step)
            or not prior["calls"] or any(self.call_key(step - 1, call["id"]) not in self.results for call in prior["calls"])
        ):
            return "Invalid rolling context compaction receipt"
        tokenizer_fallback = self.rolling_tokenizer_fallback or {}
        measured_after_fallback = "tokenizer_window" in body and tokenizer_fallback.get("step") == step
        if skipped:
            if measured_after_fallback or not valid_rolling_skip(body, policy, interactive=interactive, worker=worker):
                return "Invalid rolling context skip receipt"
            return None
        if fallback:
            from wairu.sessions.swarm_routes import MemberRoute

            route = self.worker.route if worker else None
            reason = body.get("reason")
            if (body.keys() != {"step", "reason"} or not isinstance(reason, str)
                    or reason not in ROLLING_TOKENIZER_FALLBACK_REASONS or not policy.get("tokenizer_timeout_ms")
                    or tokenizer_fallback.get("step", -1) >= step
                    or (worker and (not isinstance(route, MemberRoute) or not route.instance or not route.destination_revision))):
                return "Invalid rolling tokenizer fallback receipt"
            return None
        previous = self.interactive_cut(step) if interactive else self.rolling_cut
        if (not valid_rolling_cut(body, policy, previous, worker=worker, interactive=interactive)
                or measured_after_fallback
                or ("prior_provider_prompt_tokens" in body
                    and body["prior_provider_prompt_tokens"] != prior_worker_prompt_tokens(self, prior, policy))
                or (interactive and (not prior.get("history") or body["history"] != prior["history"]
                                     or body["task_id"] in body["source_ids"]))
                or (saved_text_reads_enabled(policy) and not valid_saved_text_roster(self, body))
                or (not worker and saved_commands_enabled(policy) and not valid_saved_command_roster(self, body))):
            return "Invalid rolling context compaction receipt"
        return None

    def _valid_context_retry(self, body):
        rejected = self.last_context_rejection
        if (self.inflight is not None or not rejected or self.context_retry_stop
                or type(body.get("step")) is not int or body["step"] != rejected["step"]
                or not self.can_prepare_context_retry(body["step"])
                or body.get("rejection_sequence") != rejected["sequence"]
                or not valid_retry_saved_text_roster(self, body) or not valid_retry_saved_command_roster(self, body)):
            return False
        authorized = self.opened.get("context_retry_target")
        if authorized and not rejected.get("request_not_sent"):
            return body.get("target") == authorized and not {"handoff", "active_handoff", "feedback"} & body.keys()
        if "target" in body:
            return False
        if "feedback" in body:
            if (not (self.feedback_context_retry or self.worker_local_feedback_retry)
                    or "limits" in rejected["rejection"]
                    or not self._has_compact_feedback_sources(body["step"], body["feedback"])):
                return False
            if not {"handoff", "active_handoff"} & body.keys():
                return True
            if not measured_native_context_excess(rejected):
                return False
        if "active_handoff" in body:
            return self._valid_active_context_retry(body)
        proposal = body.get("handoff")
        if not isinstance(proposal, dict) or proposal.get("source_session") != self.opened["llmcore_session_id"]:
            return False
        worker = self.stream_category == "swarm-turn"
        if not (worker or self.max_context_retries > 1 or {"saved_text_reads", "saved_commands"} & body.keys()):
            return True
        active = self.active_handoff or {}
        prior = (self.context_retry_handoff or {}).get("handoff")
        sources = proposal.get("source_ids")
        if prior and (not isinstance(sources, list) or sources[:len(prior["source_ids"])] != prior["source_ids"]):
            return False
        return (proposal.get("source_turn") == self.id
                and proposal.get("through_seq") == rejected["sequence"]
                and proposal.get("storage") == (self.provider_attempt or {}).get("completion", {}).get("store")
                and proposal.get("previous") == active.get("proposal")
                and proposal.get("previous_sequence") == active.get("sequence", 0)
                and (not worker or type(proposal.get("retain_assignment")) is bool))

    def _valid_active_context_retry(self, body):
        decision = body["active_handoff"]
        step = body.get("step")
        policy = self.opened.get("interactive_compaction")
        rejected = self.last_context_rejection or {}
        prior = self.steps.get(step - 1) if type(step) is int else None
        return (
            bool(policy and prior and rejected.get("step") == step and "limits" not in rejected.get("rejection", {}))
            and body.keys() - {"feedback"} == {"step", "rejection_sequence", "active_handoff"}
            and body["rejection_sequence"] == rejected["sequence"]
            and isinstance(decision, dict) and decision.get("step") == step
            and decision.get("store") == (self.provider_attempt or {}).get("completion", {}).get("store")
            and decision.get("history") == prior.get("history")
            and valid_rolling_cut(decision, policy, self.interactive_cut(step), interactive=True, reactive=True)
            and decision["task_id"] not in decision["source_ids"]
            and (not saved_text_reads_enabled(policy) or valid_saved_text_roster(self, decision))
            and (not saved_commands_enabled(policy) or valid_saved_command_roster(self, decision))
        )

    async def add(self, kind: str, key: str, *, before_insert=None, **body: Any) -> None:
        from wairu.sessions.turn_cancellation import PROTECTED_ADMISSIONS, require_no_cancel

        if kind == "check.local_fallback" and body != self.local_verifier_candidate(body.get("step")):
            raise ValueError("A local verifier needs its original settled verifier request")
        if kind == READ_EDIT_REFRESHED and not valid_reserved_edit_refresh(self, body):
            raise ValueError("The source refresh does not match an unused final edit reservation")
        if kind == "findings.repair_requested":
            from wairu.sessions.turn_findings import findings_repair_candidate

            prior_findings = before_insert

            def before_insert(db):
                if prior_findings is not None:
                    prior_findings(db)
                if contract_digest(body) != contract_digest(findings_repair_candidate(db, self)):
                    raise ValueError("The findings repair differs from the settled answer and source evidence")

        if kind == HEADLESS_PROMPT_EVENT and "required_findings" in self.opened:
            from wairu.sessions.turn_findings import required_findings_prompt

            if body.get("findings_text") != required_findings_prompt(self.opened["required_findings"]):
                raise ValueError("Findings instructions differ from the admitted manifest")

        if kind == "turn.closed" and "required_findings" in self.opened:
            from wairu.sessions.turn_findings import findings_repair_candidate, required_turn_findings

            prior_close = before_insert

            def before_insert(db):
                if prior_close is not None:
                    prior_close(db)
                verdict = required_turn_findings(db, self, body)
                if contract_digest(body.get("required_findings")) != contract_digest(verdict):
                    raise ValueError("The findings verdict differs from the recorded source evidence")
                if (verdict["status"] == "incomplete" and verdict["observed_lines"]
                        and not body.get("tool_stop") and not body.get("output_truncated")
                        and not body.get("response_validation", {}).get("reason")
                        and findings_repair_candidate(db, self) is not None):
                    raise ValueError("The findings verdict still has an available correction")

        if kind == "attempt.started" and {"summary_source_retirement", "summary_source_snapshot"} & body.keys():
            from wairu.sessions.summary_source_retirement import verify_summary_receipts

            check_admission = before_insert

            def before_insert(db):
                if check_admission is not None:
                    check_admission(db)
                verify_summary_receipts(db, self, body.get("summary_source_retirement"), body.get("summary_source_snapshot"))
        if kind == "attempt.started" and ("prior_live_source_retirement" in body or body.get("worktree_retry_sources")):
            from wairu.sessions.prior_live_sources import verify_prior_source_evidence

            check_sources = before_insert

            def before_insert(db):
                if check_sources is not None:
                    check_sources(db)
                verify_prior_source_evidence(db, self, body)

        if self.category == "coding":
            if (kind == "turn.opened" and "pool_input_limit" in body
                    and body["version"] != CAPPED_CODING_POOL_TURN_VERSION):
                body["coding_pool_profile_version"] = body["version"]
                body["version"] = CAPPED_CODING_POOL_TURN_VERSION
            elif (kind == "turn.opened" and body.get("direct_input_window")
                    and body["version"] != DIRECT_INPUT_WINDOW_TURN_VERSION):
                body["direct_input_window_profile_version"] = body["version"]
                body["version"] = DIRECT_INPUT_WINDOW_TURN_VERSION
            elif kind == "attempt.pool_input_refused":
                self._lite_pool_refusal(body)
            elif kind == "attempt.pool_cooldown":
                self._pool_cooldown(body)
            if kind == "turn.opened" and body["version"] not in TOOL_SCHEMA_TURN_VERSIONS:
                if "tool_search_exact_names" in body:
                    body["tool_schema_profile_version"] = body["version"]
                    body["version"] = EXACT_TOOL_SEARCH_TURN_VERSION
                elif "tool_schema_eager" in body:
                    body["tool_schema_profile_version"] = body["version"]
                    body["version"] = EAGER_TOOL_SCHEMA_TURN_VERSION
        native_input_refusal = (
            kind == "attempt.context_rejected" and "input_limit" in body.get("rejection", {})
            and (self.category == "coding" or (self.category == "swarm-turn" and self.worker.engine is None))
        )
        guarded_query_refusal = (
            kind == "attempt.not_sent" and body.get("context_source") == "chat_request" and self.budget_id is not None
        )
        if native_input_refusal:
            self._validate_reactive_input_refusal(body)
        if self.budget_id and (native_input_refusal or guarded_query_refusal):
            from wairu.sessions.spending import BudgetLedger

            completion = (self.provider_attempt or {}).get("completion") or {}
            if not completion.get("spend"):
                raise ValueError("A guarded input refusal requires the saved spending request")
            key = completion["key"]
            attempts = self.pool.attempt_ids(key) if self.pool else [key]
            ledger = BudgetLedger(self.journal, self.workspace)
            prior_refusal_check = before_insert

            def before_insert(db):
                if prior_refusal_check is not None:
                    prior_refusal_check(db)
                if ledger.has_admission(db, self.budget_id, attempts):
                    raise UnsettledTurn("provider_outcome_unknown", "The input refusal lacks a no-send ledger check")
        if kind == "attempt.not_sent" and "pool_refusal_sequence" in body:
            self._validate_lite_pool_stop(body)
            prior_stop_check = before_insert

            def before_insert(db):
                if prior_stop_check is not None:
                    prior_stop_check(db)
                if self.provider_no_send_source(db) not in ("spend_ledger", "pool_input_refusal"):
                    raise JournalConflict("A stopped Lite pool requires verified no-send evidence")

        if observes_verifier_edits(self, kind, body):
            body["required_edit_inputs"] = await asyncio.to_thread(observe_verifier_edits, self)
            try:
                validate_verifier_edit_observation(self, kind, body)
            except ValueError as exc:
                raise UnsettledTurn("outcome_unknown", str(exc)) from exc
        if kind in ROLLING_COMPACTION_EVENTS and (error := self._rolling_event_error(kind, body)):
            raise RejectedRollingCut(error)
        if kind == "context.retry.prepared" and not self._valid_context_retry(body):
            raise UnsettledTurn("context_recovery_stopped", "The prepared retry has invalid saved-evidence bindings")
        if kind in ROLLING_TOKENIZER_FALLBACK_EVENTS and (error := self._rolling_event_error(kind, body)):
            raise ValueError(error)
        if kind == "feedback.offloaded" and "serving" in body:
            self._feedback_offload_record(body)

        if kind == "turn.closed":
            prior_validation = before_insert

            def before_insert(db):
                self._validate_close(body, self.tail + 1)
                if prior_validation is not None:
                    prior_validation(db)
        if self.opened.get("editor_buffer_guard") and kind in {"attempt.started", "effect.started", "turn.closed"}:
            body["editor_buffer_guard"] = True
        if self.opened.get("editor_edit_handoff") and kind in _EDITOR_HANDOFF_EVENTS:
            body["editor_edit_handoff"] = EDITOR_HANDOFF_VERSION
        if self.opened.get("editor_patch") and kind in _EDITOR_HANDOFF_EVENTS:
            body["editor_patch"] = self.opened["editor_patch"]
        if self.cancellation_enabled and kind in PROTECTED_ADMISSIONS:
            prior = before_insert

            def before_insert(db):
                require_no_cancel(db, self.workspace, self.id, kind)
                if self.opened.get("headless_pause") and kind in PAUSE_FENCED:
                    require_no_pause(db, self.workspace, self.id)
                if prior is not None:
                    prior(db)

        sequence = await self.record(f"{kind}/{key}", kind, body, before_insert=before_insert)
        self._apply(kind, body, sequence)
        if self._on_receipt is not None:
            self._on_receipt(self.id, kind, body, sequence)

    def native_patch_proposals(self, step, call_id):
        return self.steps.get(step, {}).get("calls", ())

    @property
    def file_publication_enabled(self) -> bool:
        return (self.step_scoped and self.stream_category == "coding" and not self.opened.get("editor_buffer_guard"))

    def check_native_file_effect(self, body):
        step, call_id, proof = body.get("step"), body["call_id"], body["proof"]
        key = self.call_key(step, call_id)
        approval = self.approvals.get(key, {})
        calls = self.steps.get(step, {}).get("calls", ())
        if not self.step_scoped or key in self.effects or key in self.results or approval.get("approved") is not True:
            raise ValueError("The pending file effect has no exact approval")
        if "patch_files" in proof:
            patch = proof["patch_files"]
            calls = self.native_patch_proposals(step, call_id)
            if (self.opened.get("editor_edit_handoff") or set(proof) != {"patch_files"} or not valid_patch_proof(patch)
                    or not self.allows_patch_targets(patch["files"]) or approval.get("files") != patch["files"]
                    or len(calls) != 1 or calls[0]["id"] != call_id or calls[0]["name"] != PATCH_FILES
                    or (self.interactive and self.requests.get(key, {}).get("files") != patch["files"])):
                raise ValueError("Recorded patch differs from its approved file images")
            return
        if (proof.keys() - {"path", "before", "after", "failed_edits", "undo_token", "publication"}
                or {field: proof.get(field) for field in ("path", "before", "after")} != approval.get("file")
                or not any(call["id"] == call_id and call["name"] in MUTATING_FILE_TOOLS for call in calls)):
            raise ValueError("Recorded file images differ from the approved edit")
        if "publication" in proof and (not self.file_publication_enabled
                                       or proof["before"] == proof["after"] or proof["publication"] is not True):
            raise ValueError("Invalid single-file publication policy")
        if "undo_token" in proof and (self.stream_category != "coding" or proof["before"] == proof["after"]
                                     or proof["undo_token"] != single_edit_undo_token(self.id, step, call_id)):
            raise ValueError("Single-file undo images differ from the recorded edit")

    def adopt_file_effect(self, body, sequence):
        """Project the start committed by the joined, serial file writer."""
        if sequence != self.tail + 1:
            raise JournalConflict("The file write start is outside the current turn boundary")
        self.tail = sequence
        self._apply("effect.started", body, sequence)
        if self._on_receipt is not None:
            self._on_receipt(self.id, "effect.started", body, sequence)

    @contextmanager
    def coordinate(self, *, keep_wal: bool = False) -> Iterator[None]:
        """Keep a durable diagnostic for an unsettled turn before releasing its lease."""
        with self.claim(wait_seconds=0.5), self.journal.retain_wal_sync(enabled=keep_wal):
            try:
                yield
            except UnsettledTurn as exc:
                diagnostic = exc.diagnostic()
                if self.opened and not self.closed and self.blocked != diagnostic:
                    asyncio.run(self.add("recovery.blocked", str(self.tail), **diagnostic))
                raise

    @asynccontextmanager
    async def coordinate_interactive(self, *, keep_wal: bool | None = False) -> AsyncIterator[None]:
        """Claim the turn. With None, inherit the caller's journal retention scope."""
        wal = nullcontext() if keep_wal is None else self.journal.retain_wal(enabled=keep_wal)
        with self.claim():
            async with wal:
                try:
                    yield
                except UnsettledTurn as exc:
                    diagnostic = exc.diagnostic()
                    if self.opened and not self.saved_answer_only and self.blocked != diagnostic:
                        await self.add("recovery.blocked", str(self.tail), **diagnostic)
                    raise

    async def open_interactive(self, *, submission=None, reference_dirs=None, reserve_check_round=False,
                               observed_dialogue: str | None = None, **body) -> None:
        from wairu.sessions.background_questions import BackgroundFollowup, bind_background_followup
        from wairu.sessions.coding_handoff import _event, handoff_pin
        from wairu.sessions.conversation_goals import ConversationGoal, GoalRound
        from wairu.sessions.followups import Followup, bind_followup
        from wairu.sessions.turn_steering import install_steering_inbox
        from wairu.sessions.turn_submissions import bind_submission
        from wairu.sessions.user_questions import protect_question_profile

        if "memory_recall" in body:
            from wairu.sessions.memory_recall import validate_recorded_recall

            validate_recorded_recall(
                body["memory_recall"], query=body.get("display_prompt"), prompt=body.get("prompt"),
                system_prompt=body.get("system_prompt"),
            )

        current = body["llmcore_session_id"]

        def read_pin():
            try:
                with self.journal.transaction() as db:
                    sequence, handoff = _event(db, self.workspace, self.parent, current)
                    if handoff is not None:
                        return {"sequence": sequence, "proposal": contract_digest(handoff)}, (
                            handoff.get("summary", {}).get("projection") == "model"
                        )
            except (FileNotFoundError, UninitializedJournal):
                pass
            return None, False

        pin, model_handoff = await asyncio.to_thread(read_pin)
        if not model_handoff and (body.get("compaction") or {}).get("auto") != "model":
            body.pop("summary_source_history", None)
            body.pop("summary_live_limits", None)
        if "context_retry_target" in body:
            version = ROUTED_CONTEXT_RECEIPT_VERSION
        elif body.get("compaction", {}).get("reactive"):
            version = REACTIVE_CONTEXT_RECEIPT_VERSION
        elif "compaction" in body:
            version = COMPACTION_RECEIPT_VERSION
        elif "workspace_instructions" in body:
            version = FILE_INSTRUCTION_RECEIPT_VERSION
        else:
            version = HANDOFF_RECEIPT_VERSION if pin else INTERACTIVE_RECEIPT_VERSION
        if "budget_id" in body:
            if version not in _BUDGETED_INTERACTIVE_PROFILES:
                raise UnsettledTurn("contract_changed", "The requested context policy is incompatible with budgeted streams")
            body["profile_version"] = version
            version = POOLED_INTERACTIVE_RECEIPT_VERSION if "budget_pool" in body else BUDGETED_INTERACTIVE_RECEIPT_VERSION
        if "swarm_scope" in body:
            validate_swarm_scope(body["swarm_scope"], current)
            body["swarm_profile"] = version
            version = SWARM_INTERACTIVE_RECEIPT_VERSION
        if "program_profile" in body:
            if not valid_profile(body["program_profile"]):
                raise ValueError("Invalid coding program admission")
            body["program_profile_version"] = version
            version = ACP_PROGRAM_TURN_VERSION if body.get("editor_buffer_guard") else PROGRAM_TURN_VERSION
        if "plan_policy" in body:
            if version not in _INTERACTIVE_VERSIONS or not valid_pin(body["plan_policy"]):
                raise ValueError("Invalid planning admission")
            body["plan_profile_version"] = version
            version = CRITERIA_PLAN_TURN_VERSION
        if "task_policy" in body:
            if (version in PLAN_TURN_VERSIONS or not valid_task_policy(body["task_policy"])):
                raise ValueError("Invalid task admission")
            body["task_profile_version"] = version
            version = TASK_TURN_VERSION
        if "response_schema" in body:
            body["response_schema_profile_version"] = version
            version = STRUCTURED_INTERACTIVE_TURN_VERSION
        if reserve_check_round and "required_check" not in body:
            raise ValueError("A reserved check round requires an exact verifier")
        if "required_check" in body:
            body["required_check_profile_version"] = version
            if reserve_check_round:
                if "checkpoints" in body:
                    version = (INTERACTIVE_READY_CHECKPOINTS_TURN_VERSION
                               if any(READY_CHECKPOINT_FIELDS & row.keys() for row in body["checkpoints"])
                               else INTERACTIVE_CHECKPOINTS_TURN_VERSION)
                elif "check_checkpoint_command" in body:
                    version = INTERACTIVE_SMOKE_CHECK_TURN_VERSION
                elif "finish_after_check" in body:
                    version = INTERACTIVE_CHECK_FINISH_TURN_VERSION
                elif "check_after_rounds" in body:
                    version = INTERACTIVE_CHECKPOINT_TURN_VERSION
                else:
                    version = RESERVED_INTERACTIVE_CHECK_TURN_VERSION
            else:
                version = INTERACTIVE_REQUIRED_CHECK_TURN_VERSION
            timeout = "required_check_timeout" in body
            body["required_check_evidence"] = required_check_evidence_version(
                version, body.get("checkpoints", ()), timeout=timeout,
                optional_preview=timeout and "required_check_tail_lines" not in body,
            )

        followup = submission if isinstance(submission, BackgroundFollowup) else None
        local_followup = submission if isinstance(submission, Followup) else None
        goal_round = submission if isinstance(submission, GoalRound) else None
        if goal_round is not None:
            body["goal_round"] = {"goal_id": goal_round.goal_id, "ordinal": goal_round.ordinal}
        if followup is not None:
            body["background_reply"] = followup.provenance
        if followup is not None or local_followup is not None or goal_round is not None:
            submission = None

        def require_idle(db):
            require_idle_recorded_conversation(db, self.workspace, self.parent)
            if observed_dialogue is not None:
                require_current_dialogue(db, self.workspace, self.parent, current, observed_dialogue)
            if selection := body.get("participant_guidance"):
                from wairu.sessions.participant_guidance import bind_participant_guidance

                bind_participant_guidance(db, self.journal, self.workspace, self.parent, selection)
            if reference_dirs is not None:
                from wairu.sessions.reference_dirs import reference_dirs_in

                if reference_dirs != reference_dirs_in(db, self.workspace, self.parent):
                    raise JournalConflict("Reference directories changed during admission. Submit the turn again.")
            require_plan_pin(db, self.workspace, self.parent, body.get("plan_policy"), body.get("accepted_plan"))
            archive = _archive_binding(db, self.workspace, self.parent, current)
            if archive and archive["destination_session"] != current:
                raise JournalConflict("Conversation was archived. Reopen the parent session.")
            if pin != handoff_pin(db, self.workspace, self.parent, current):
                raise JournalConflict("A handoff changed during admission. Submit the turn again.")
            if goal_round is not None:
                ConversationGoal(self.journal, self.workspace, self.parent).bind(
                    db, goal_round, self.id, body.get("display_prompt"),
                )
            bind_submission(db, self.workspace, self.parent, self.id, body.get("display_prompt"), submission,
                            response_schema=body.get("response_schema"))
            if local_followup is not None:
                options = body.get("options", {})
                if local_followup.image_count and options.get("require_attachments") is not True:
                    raise JournalConflict("The follow-up requires its admitted images")
                bind_followup(db, self.workspace, self.parent, self.id, body.get("display_prompt"),
                              local_followup, options.get("attachments") or ())
            if followup is not None:
                bind_background_followup(db, self.workspace, self.parent, self.id, body.get("display_prompt"), followup)
            owner_steering = body.get("owner_steering") is True
            if body.get("attached_steering") is True or owner_steering:
                install_steering_inbox(db, owner=owner_steering)
            if body.get("interactive_questions") is True:
                protect_question_profile(db, version=body.get("question_version"))
            if body.get("editor_buffer_guard") is True:
                db.execute("""
                    CREATE TRIGGER IF NOT EXISTS protect_editor_buffer_guard BEFORE INSERT ON events
                    WHEN NEW.kind IN ('attempt.started','effect.started','turn.closed')
                     AND json_type(NEW.body,'$.editor_buffer_guard') IS NOT 'true'
                     AND EXISTS (SELECT 1 FROM events WHERE stream=NEW.stream AND seq=1
                                 AND json_type(body,'$.editor_buffer_guard')='true')
                    BEGIN SELECT RAISE(ABORT,'Recorded editor turns require a compatible owner'); END
                """)
            if body.get("editor_edit_handoff") == EDITOR_HANDOFF_VERSION:
                db.execute("""
                    CREATE TRIGGER IF NOT EXISTS protect_editor_edit_handoff BEFORE INSERT ON events
                    WHEN NEW.kind IN ('attempt.started','effect.started','tool.result','turn.closed')
                     AND (json_type(NEW.body,'$.editor_edit_handoff') IS NOT 'integer'
                          OR json_extract(NEW.body,'$.editor_edit_handoff') != 1)
                     AND EXISTS (SELECT 1 FROM events WHERE stream=NEW.stream AND seq=1
                                 AND json_extract(body,'$.editor_edit_handoff')=1)
                    BEGIN SELECT RAISE(ABORT,'Recorded editor handoff requires a compatible owner'); END
                """)
            if body.get("editor_patch"):
                db.execute("""
                    CREATE TRIGGER IF NOT EXISTS protect_editor_patch BEFORE INSERT ON events
                    WHEN NEW.kind IN ('attempt.started','effect.started','tool.result','turn.closed')
                     AND EXISTS (SELECT 1 FROM events WHERE stream=NEW.stream AND seq=1
                                 AND json_extract(body,'$.editor_patch') IS NOT NULL
                                 AND (NEW.kind='tool.result' OR json_type(NEW.body,'$.editor_buffer_guard')='true')
                                 AND (json_extract(body,'$.editor_edit_handoff') IS NULL OR
                                      json_extract(NEW.body,'$.editor_edit_handoff')=1)
                                 AND json_extract(body,'$.editor_patch') IS NOT json_extract(NEW.body,'$.editor_patch'))
                    BEGIN SELECT RAISE(ABORT,'Recorded editor patches require a compatible owner'); END
                """)

        await self.add(
            "turn.opened", "", version=version,
            repeated_tool_failure=REPEATED_TOOL_FAILURE_POLICY,
            host_tool_validation=foreground_source_validation(body),
            **({"output_limit_redraft": OUTPUT_LIMIT_REDRAFT_POLICY}
               if not {"plan_policy", "response_schema", "output_limit_redraft"}.intersection(body) else {}),
            parent_session=self.parent, before_insert=require_idle,
            output_reader=(HANDOFF_SEARCH_OUTPUT_READER_VERSION
                           if (pin or body.get("compaction")) and "plan_policy" not in body
                           else FLAT_SEARCH_OUTPUT_READER_VERSION),
            shell_output_excerpt=SHELL_OUTPUT_EXCERPT_VERSION,
            mcp_output=MCP_OUTPUT_VERSION,
            **({"swarm_result_reader": True, "default_swarm_reviews": True,
                "swarm_result_sources": GROUPED_COUNCIL_ARCHIVE_SOURCES}
               if "plan_policy" not in body else {}),
            **({"history_handoff": pin} if pin else {}),
            **({"submission_id": submission.command_id} if submission is not None else {}), **body,
        )

    @property
    def version(self) -> int | None:
        for key in ("swarm_profile", "program_profile_version", "plan_profile_version", "task_profile_version",
                    "headless_context_profile_version", "headless_route_profile_version", "response_schema_profile_version",
                    "required_check_profile_version", "guarded_worker_profile_version"):
            if key in self.opened:
                return self.opened[key]
        return coding_opening_version(self.opened)

    @property
    def guarded_feedback_context(self) -> bool:
        return guarded_worker_context_version(self.opened) in (
            GUARDED_WORKER_FEEDBACK_TURN_VERSION, *GUARDED_WORKER_STEERING_VERSIONS,
        )

    def requires_guarded_context(self, step: int) -> bool:
        return (
            (self.category == "coding" and bool(self.opened.get("pool_input_limit")))
            or self.guarded_feedback_context
            or (step == 0 and guarded_worker_context_version(self.opened) == GUARDED_WORKER_CONTEXT_TURN_VERSION)
        )

    @property
    def revisioned_file_reads(self) -> bool:
        return self.opened.get("revisioned_file_reads") is True or self.opened.get("repair_revisioned_reads") is True

    @property
    def planning(self) -> bool:
        return self.session_profile in PLAN_TURN_VERSIONS

    @property
    def session_profile(self) -> int | None:
        return self.opened.get("response_schema_profile_version",
                               self.opened.get("required_check_profile_version", coding_opening_version(self.opened)))

    @property
    def interactive(self) -> bool:
        return self.version in _INTERACTIVE_VERSIONS

    @property
    def coding_rolling_policy(self):
        return self.opened.get("interactive_compaction") or self.opened.get("headless_compaction")

    def interactive_cut(self, step, *, apply_retry=False):
        """Bind a retry cut only after checking the original attempt's request."""
        current = self.rolling_cut
        retry = self.context_retry_active_handoff or {}
        if ((decision := retry.get("active_handoff")) and (step > retry["step"] or (apply_retry and step == retry["step"]))
                and (not current or current["sequence"] < retry["sequence"])):
            return {**decision, "sequence": retry["sequence"]}
        return current

    def pressure_sequence(self, step):
        skipped = self.rolling_skip or {}
        if (self.opened.get("interactive_compaction") or self.stream_category == "swarm-turn") and skipped.get("step") == step:
            return skipped["sequence"]
        return (self.interactive_cut(step, apply_retry=True) or self.context_pressure or {}).get("sequence")

    @property
    def headless_program(self) -> bool:
        profile = self.opened.get("headless_context_profile_version", self._headless_profile)
        return profile == HEADLESS_PROGRAM_TURN_VERSION

    @property
    def headless_context(self) -> bool:
        return self._headless_profile in _HEADLESS_CONTEXT_VERSIONS

    @property
    def headless_task_context(self) -> bool:
        return self.opened.get("pin_task") is True or self._headless_profile in (
            HEADLESS_TASK_CONTEXT_TURN_VERSION, HEADLESS_BOUNDED_CONTEXT_TURN_VERSION,
        )

    @property
    def local_stall_at(self) -> int | None:
        stall = self.tool_stall
        if (self.opened.get("headless_local_stall") != HEADLESS_LOCAL_STALL_POLICY or not stall
                or stall.get("reason", TOOL_STALLED) not in FAILURE_STALL_REASONS or self.inflight is not None
                or stall["step"] != max(self.steps, default=-1)
                or (self.provider_attempt or {}).get("step", -1) > stall["step"]):
            return None
        next_step = stall["step"] + 1
        if check_follows_tool_stall(self, next_step) and (self.check_reminder_step == next_step or (
            self.check_reminder_step is None and check_reminder_needed(self)
        )):
            return None
        return stall["sequence"]

    @property
    def _headless_profile(self) -> int | None:
        return self.opened.get("headless_route_profile_version",
                               self.opened.get("required_check_profile_version", coding_opening_version(self.opened)))

    @property
    def program_profile(self) -> dict | None:
        if self.headless_program:
            return self.program_admission["profile"] if self.program_admission else None
        return self.opened.get("program_profile")

    @property
    def program_editor_mode(self) -> str | None:
        return program_editor_mode(self.opened)

    @property
    def attached_steering(self) -> bool:
        return self.interactive and self.opened.get("attached_steering") is True

    @property
    def steering_enabled(self) -> bool:
        return (self.attached_steering or (self.interactive and self.opened.get("owner_steering") is True)
                or self.opened.get("headless_steering") is True)

    @property
    def cancellation_enabled(self) -> bool:
        return self.interactive or self.opened.get("headless_cancellation") is True

    @property
    def interactive_questions(self) -> bool:
        return self.interactive and self.opened.get("interactive_questions") is True

    @property
    def questions_enabled(self) -> bool:
        return self.interactive_questions or self.opened.get("headless_questions") is True

    @property
    def question_forms(self) -> bool:
        return self.questions_enabled and self.opened.get("question_version") in (2, 3)

    @property
    def background_questions(self) -> bool:
        return self.interactive_questions and self.opened.get("question_version") == 3

    @property
    def question_markers(self) -> dict[str, Any]:
        return {field: self.opened[field] for field in ("interactive_questions", "headless_questions", "question_version")
                if field in self.opened}

    @property
    def step_scoped(self) -> bool:
        return self.version in (
            CODING_RECEIPT_VERSION, BUDGETED_CODING_RECEIPT_VERSION, POOLED_CODING_RECEIPT_VERSION,
            *STRUCTURED_CODING_VERSIONS.values(),
        ) or self.interactive

    @property
    def repeatable_file_reads(self) -> bool:
        return self.step_scoped and not self.planning and (
            self.stream_category == "coding"
            or (self.stream_category == "swarm-turn" and "worktree" not in self.opened.get("worker", {}))
        )

    def repeatable_local_read(self, name: str) -> bool:
        return self.repeatable_file_reads or (
            self.step_scoped and not self.planning and name == "read_file_ranges" and self.stream_category == "swarm-turn"
            and "worktree" in self.opened.get("worker", {})
        )

    def is_response_repair(self, step: int | None) -> bool:
        return self.response_repair is not None and step == self.response_repair["step"]

    @property
    def admitted_tool_round_limit(self) -> int:
        if self.stream_category == "swarm-turn":
            return self.opened["rounds"]
        return self.opened.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS)

    @property
    def allows_boundary_argument_extension(self) -> bool:
        # Swarm uses the same field to admit repair in the next worker iteration.
        return self.stream_category == "coding" and (
            self.opened.get("retry_argument_at_boundary") is True
            or self.opened.get("repair_retry_correction_proposal") is True
        )

    @property
    def boundary_argument_repair_step(self) -> int | None:
        if self.allows_boundary_argument_extension:
            step = self.admitted_tool_round_limit - self.check_round_reserved
            if self.steps.get(step - 1, {}).get("boundary_argument_repair") is True:
                return step
        return None

    def can_extend_argument_rejection(self, step: int, rejection: dict) -> bool:
        if (not self.allows_boundary_argument_extension or not self.step_scoped
                or type(step) is not int or step < 0 or step + 1 != self.ordinary_tool_round_limit
                or self.boundary_argument_repair_step is not None or self.check_reminder_step is not None
                or step in self.checkpoints or self.check_finish is not None or self.tool_stall):
            return False
        issue = rejection.get("issue")
        if rejection.get("reason") != "rejected" or not valid_tool_proposal_issue(issue):
            return False
        if (issue["code"] == "unadvertised_tool" and self.opened.get("repair_retry_correction_proposal") is True
                and focused_correction_editor(self, step)):
            return True
        return (self.opened.get("retry_argument_at_boundary") is True and issue["code"] == "argument_schema"
                and "violations" in issue)

    @property
    def tool_round_limit(self) -> int:
        return self.admitted_tool_round_limit + (self.boundary_argument_repair_step is not None)

    @property
    def check_round_reserved(self) -> bool:
        return coding_opening_version(self.opened) in RESERVED_CHECK_TURN_VERSIONS

    @property
    def ordinary_tool_round_limit(self) -> int:
        return self.tool_round_limit - self.check_round_reserved

    @property
    def check_checkpoint_step(self) -> int | None:
        deadline = self.opened.get("check_after_rounds")
        return self.checkpoint_allocations.get(deadline, {}).get("step")

    @property
    def check_checkpoint(self) -> dict[str, int] | None:
        if (step := self.check_checkpoint_step) is not None:
            return {"step": step, "sequence": self.checkpoints[step]}
        return None

    def checkpoint_command(self, step: int) -> str | None:
        if step == self.check_checkpoint_step:
            return self.opened.get("check_checkpoint_command") or self.opened["required_check"]
        if "repair_edit_check_limit" in self.opened and step in self.checkpoint_allocations:
            return self.opened["required_check"]
        if step == self.before_completion or step == (self.required_edits_checkpoint or {}).get("step"):
            return self.opened["required_check"]
        return next((row["command"] for row in self.opened.get("checkpoints", ())
                     if self.checkpoint_allocations.get(row["after_rounds"], {}).get("step") == step), None)

    def check_checkpoint_status(self) -> dict[str, Any] | None:
        if (rounds := self.opened.get("check_after_rounds")) is not None:
            command = self.opened.get("check_checkpoint_command")
            if self.opened.get("repair_verify_after_edit") is True:
                event = self.checkpoint_allocations.get(rounds, {})
                step = event.get("step")
                return {"after_rounds": rounds, "ready_on_edit": True, **(self.check_checkpoint or {}),
                        **({"ready_edits_observed": len(event["ready_edits"]),
                            "result": smoke_check_report(self, step, self.opened["required_check"])} if event else {})}
            result = smoke_check_report(self, self.check_checkpoint_step, command) if command else None
            return {"after_rounds": rounds, **(self.check_checkpoint or {}), **({"result": result} if result else {})}
        return None

    def checkpoint_status_fields(self) -> dict[str, Any]:
        fields = {}
        if event := self.required_edits_checkpoint:
            step = event["step"]
            fields["required_edits_checkpoint"] = {
                "step": step, "sequence": self.checkpoints[step], "after_required_edits": True,
                "ready_edits_observed": len(event["ready_edits"]),
                "result": smoke_check_report(self, step, self.opened["required_check"]),
            }
        if "repair_edit_check_limit" in self.opened:
            return {"checkpoints": [
                {"step": step, "sequence": self.checkpoints[step], "after_rounds": self.opened["check_after_rounds"],
                 "ready_on_edit": True, "ready_edits_observed": len(event["ready_edits"]),
                 "result": smoke_check_report(self, step, self.opened["required_check"])}
                for step, event in sorted(self.checkpoint_allocations.items())
            ], **fields}
        if schedule := self.opened.get("checkpoints"):
            checks = []
            for row in schedule:
                deadline = row["after_rounds"]
                event = self.checkpoint_allocations.get(deadline, {})
                step = event.get("step")
                check = {"after_rounds": deadline, "result": smoke_check_report(self, step, row["command"])}
                if row.get("require_ready"):
                    check["require_ready"] = True
                if row.get("independent"):
                    check["independent"] = True
                if "ready_after" in row:
                    check["ready_command_sha256"] = contract_digest({"command": row["ready_after"]})
                if "ready_files" in row:
                    check["ready_files_count"] = len(row["ready_files"])
                if paths := checkpoint_ready_edit_paths(row.get("ready_edits"), self.opened.get("required_edit_paths", ())):
                    check["ready_edits_count"] = len(paths)
                if step is not None:
                    check.update(step=step, sequence=self.checkpoints[step])
                    if ready := event.get("ready_result_sequence"):
                        check["ready_result_sequence"] = ready
                    if files := event.get("ready_files"):
                        check["ready_files_observed"] = len(files)
                    if edits := event.get("ready_edits"):
                        check["ready_edits_observed"] = len(edits)
                    if fallback := self.local_verifier_fallbacks.get(step):
                        check["local_verifier_at"] = fallback["sequence"]
                checks.append(check)
            return {"checkpoints": checks, **fields}
        if checkpoint := self.check_checkpoint_status():
            fields["check_checkpoint"] = checkpoint
        return fields

    def check_checkpoint_candidate(self, step: object, *, observe_files: bool = False, recorded: dict | None = None) -> dict | None:
        if (type(step) is not int or step in self.checkpoints or self.check_reminder_step is not None
                or step == (self.check_repair_needed or {}).get("step")
                or self.inflight is not None or self.closed or self.cancelled or self.tool_stall
                or step != max(self.steps, default=-1) + 1):
            return None
        before = self._before_completion_candidate(step)
        if before is not None:
            return before
        if step and not self._settled_tool_group(step - 1):
            return None
        scheduled = self._configured_checkpoint_candidate(step, observe_files=observe_files, recorded=recorded)
        if scheduled is not None:
            return scheduled
        return self._required_edits_checkpoint_candidate(step, observe_files=observe_files, recorded=recorded)

    def _configured_checkpoint_candidate(self, step: int, *, observe_files: bool, recorded: dict | None) -> dict | None:
        deferred = base_check_evidence_policy(self.opened) in DEFERRED_CHECKPOINT_EVIDENCE_VERSIONS
        if deferred and not valid_check_after_rounds(step, self.tool_round_limit):
            return None
        if (schedule := self.opened.get("checkpoints")) is None:
            deadline = self.opened.get("check_after_rounds")
            if deadline is None:
                return None
            if self.opened.get("repair_verify_after_edit") is True:
                multi_limit = self.opened.get("repair_edit_check_limit")
                if (len(self.checkpoint_allocations) >= (multi_limit or 1)
                        or not 0 < step <= deadline or not check_reminder_needed(self)):
                    return None
                from wairu.sessions.required_edits import repair_checkpoint_edit_readiness

                if edits := repair_checkpoint_edit_readiness(
                    self, step, observe=observe_files, recorded=recorded.get("ready_edits") if recorded else None,
                ):
                    return {"step": step, "ready_edits": edits,
                            **({"after_rounds": deadline} if multi_limit is None else {})}
                return None
            if (deadline in self.checkpoint_allocations
                    or not (step == deadline or (deferred and deadline < step)) or not check_reminder_needed(self)):
                return None
            return {"step": step, **({"after_rounds": deadline} if step != deadline else {})}
        pending = (row for row in schedule if (deferred or row["after_rounds"] >= step)
                   and row["after_rounds"] not in self.checkpoint_allocations)
        for index, row in enumerate(pending):
            if index and not row.get("independent"):
                continue
            candidate = self._scheduled_checkpoint(step, row, observe_files=observe_files, recorded=recorded)
            if candidate is not None:
                check = required_check_report(self)
                return candidate if check is not None and check["status"] != "passed" else None
        return None

    def _required_edits_checkpoint_candidate(self, step: int, *, observe_files: bool, recorded: dict | None) -> dict | None:
        if (self.opened.get("verify_when_required_edits_ready") is not True
                or self.required_edits_checkpoint is not None or self.before_completion is not None
                or step - 1 in self.checkpoints or not 0 < step < self.ordinary_tool_round_limit - 1
                or not check_reminder_needed(self)):
            return None
        saved = recorded.get("ready_edits") if recorded and recorded.get("after_required_edits") is True else None
        if edits := checkpoint_edit_readiness(self, self.opened["required_edit_paths"], observe=observe_files, recorded=saved):
            return {"step": step, "after_required_edits": True, "ready_edits": edits}
        return None

    def _before_completion_candidate(self, step: int) -> dict | None:
        """Recognize the once-only opportunistic check ahead of verified synthesis.

        It follows a normally settled model reply with no tool calls and a
        pinned native history, while the exact required check is still needed
        and at least one ordinary tool round remains after the check itself.
        """
        from wairu.sessions.required_check import before_completion_check_opening, check_reminder_needed

        if (self.before_completion is not None or self.required_edits_checkpoint is not None
                or not before_completion_check_opening(self.opened)
                or self.check_finish is not None or self.response_schema is not None
                or step + 1 >= self.ordinary_tool_round_limit
                or step - 1 in self.checkpoints):
            return None
        previous = self.steps.get(step - 1)
        if (not previous or previous["calls"] or previous.get("tool_round_rejected")
                or previous.get("tool_rejection") or not previous.get("history")
                or not previous.get("text") or previous["text"].isspace()
                or output_limited_answer(previous)):
            return None
        if not check_reminder_needed(self):
            return None
        return {"step": step, "before_completion": True}

    def _scheduled_checkpoint(self, step, row, *, observe_files, recorded):
        deadline = row["after_rounds"]
        candidate = {"step": step}
        if row.get("independent"):
            candidate.update(after_rounds=deadline, independent=True)
        needs_readiness = step < deadline or row.get("require_ready") is True
        if "ready_after" in row:
            if needs_readiness:
                ready = readiness_result_sequence(self, step - 1, row["ready_after"])
                if ready is None:
                    return None
                candidate["ready_result_sequence"] = ready
            candidate["after_rounds"] = deadline
        elif "ready_files" in row:
            if needs_readiness:
                names = row["ready_files"]
                if observe_files:
                    evidence = observe_ready_files(self.workspace, names)
                else:
                    # The recorded file proof belongs to one scheduled entry.
                    evidence = recorded.get("ready_files") if recorded and recorded.get("after_rounds") == deadline else None
                if not valid_ready_file_evidence(evidence, names):
                    return None
                candidate["ready_files"] = evidence
            candidate["after_rounds"] = deadline
        elif "ready_edits" in row:
            if needs_readiness:
                saved = recorded.get("ready_edits") if recorded and recorded.get("after_rounds") == deadline else None
                paths = checkpoint_ready_edit_paths(row["ready_edits"], self.opened["required_edit_paths"])
                edits = checkpoint_edit_readiness(self, paths, observe=observe_files, recorded=saved)
                if edits is None:
                    return None
                candidate["ready_edits"] = edits
            candidate["after_rounds"] = deadline
        elif step < deadline:
            return None
        elif step > deadline:
            candidate["after_rounds"] = deadline
        return candidate

    def _settled_tool_group(self, step: int) -> bool:
        group = self.steps.get(step, {})
        calls = group.get("calls")
        return bool(calls and not group.get("tool_round_rejected") and all(
            (result := self.results.get(self.call_key(step, call["id"]))) is not None
            and result.get("pending") is None for call in calls
        ))

    def workflow_review_source_changed(self) -> bool:
        """Recognize a scoped reader's confirmed failure at the model boundary."""
        if self.category != "swarm-turn" or self.inflight is not None:
            return False
        step = max(self.steps, default=-1)
        if not self._settled_tool_group(step):
            return False
        for call in self.steps[step]["calls"]:
            saved = self.results[self.call_key(step, call["id"])]
            code = tool_error_summary(saved["result"]).get("error_code")
            if saved["executed"] and code == WORKFLOW_REVIEW_REVISION_CHANGED:
                return True
        return False

    def check_finish_candidate(self, step: object) -> dict[str, int] | None:
        if (self.opened.get("finish_after_check") is not True or self.check_finish is not None
                or self.inflight is not None or self.closed or self.cancelled or self.tool_stall
                or type(step) is not int or not 1 <= step <= self.tool_round_limit
                or step != max(self.steps, default=-1) + 1
                or (step - 1 in self.checkpoints and self.before_completion != step - 1
                    and (self.required_edits_checkpoint or {}).get("step") != step - 1
                    and not (self.opened.get("repair_verify_after_edit") is True
                             and any(row["step"] == step - 1 and row.get("ready_edits")
                                     for row in self.checkpoint_allocations.values())))
                or not self._settled_tool_group(step - 1)):
            return None
        if (edits := required_edits_report(self)) and edits["missing"]:
            return None
        if check := self._passing_check_before(step):
            return {"step": step, "result_sequence": check["result_sequence"]}
        return None

    def check_repair_candidate(self, step: object) -> dict | None:
        """Find the pass that supplies feedback to an ordinary repair round."""
        if (self.opened.get("observe_required_check_edits") is not True
                or self.check_finish is not None or self.check_reminder_step is not None
                or self.inflight is not None or self.closed or self.cancelled or self.tool_stall
                or type(step) is not int or not 1 <= step < self.ordinary_tool_round_limit
                or step != max(self.steps, default=-1) + 1 or step in self.checkpoints
                or not self._settled_tool_group(step - 1)):
            return None
        return self._passing_check_before(step)

    def _passing_check_before(self, step: int) -> dict | None:
        check = required_check_report(self)
        return check if check and check["status"] == "passed" and check["step"] == step - 1 else None

    @property
    def local_verifier_fallback(self) -> dict | None:
        return self.local_verifier_fallbacks.get(self.check_reminder_step)

    def local_verifier_command(self, step: int | None) -> str | None:
        if type(step) is not int or self.opened.get("local_verifier_fallback") is not True or not self.step_scoped:
            return None
        if step is not None and step in (self.check_reminder_step, (self.required_edits_checkpoint or {}).get("step")):
            return self.opened["required_check"]
        if any(row["step"] == step and row.get("ready_edits") for row in self.checkpoint_allocations.values()):
            return self.checkpoint_command(step)
        return None

    def local_verifier_candidate(self, step: int | None) -> dict | None:
        if (not (command := self.local_verifier_command(step))
                or step in self.local_verifier_fallbacks or self.inflight is not None
                or self.closed is not None or self.cancelled or self.paused or self.archive_request or self.archived
                or not (settled := self.steps.get(step)) or settled["calls"] or not _valid_digest(settled.get("history"))
                or step != max(self.steps) or not check_reminder_needed(self)):
            return None
        finish = settled.get("stream_finish_reason") or settled.get("buffered_finish_reason")
        if finish == "length" or settled.get("truncated_tool_stream"):
            return None
        if finish != "stop" and not settled.get("tool_rejection"):
            return None
        return {
            "step": step, "model_result_sequence": self.step_sequences[step],
            "call": {"id": f"wairu-verifier-{self.id}-{step}", "name": "run_command",
                     "arguments": verifier_arguments(self.opened, command)},
        }

    @property
    def check_summary_step(self) -> int:
        """First tools-disabled reply after a finish, exact verifier reminder or ordinary cap."""
        if self.check_finish is not None:
            return self.check_finish["step"]
        if self.check_reminder_step is not None:
            return self.check_reminder_step + 1
        return self.tool_round_limit

    def summary_verifier(self, step: int) -> dict | None:
        """Identify the exact settled pass feeding this closing step, before any later drift."""
        if type(step) is int and step == self.check_summary_step:
            return self._passing_check_before(step)
        return None

    @property
    def tool_round_limit_reached(self) -> int | None:
        if not self.opened.get("tool_limit_synthesis"):
            return None
        limit = self.tool_round_limit
        calls = self.steps.get(limit - 1, {}).get("calls", [])
        if calls and all(self.call_key(limit - 1, call["id"]) in self.results for call in calls):
            return limit
        return None

    @property
    def empty_synthesis_limit(self) -> int | None:
        policy = self.opened.get("tool_limit_synthesis")
        if self.response_schema is not None:
            return None
        if policy in (TOOL_LIMIT_SYNTHESIS_POLICY, *WORKER_SYNTHESIS_POLICIES):
            if self.check_finish is not None:
                return self.check_finish["step"]
            if (limit := self.tool_round_limit_reached) is not None:
                return limit
        return min(self.findings_repairs, default=None)

    @property
    def truncated_tool_stream(self) -> bool:
        return any(
            row.get("truncated_tool_stream") is True and not self.recovered_tool_cutoff(step, row)
            for step, row in self.steps.items()
        )

    def recovered_tool_cutoff(self, step, reply) -> bool:
        return bool(reply.get("retry_truncated_tool_stream") and self.steps.get(step + 1, {}).get("calls"))

    def can_retry_truncated_tool_proposal(self, step: int) -> bool:
        policy = self.opened.get("output_limit_redraft")
        if (policy not in TOOL_CUTOFF_RETRY_POLICIES or self.budget_id
                or not self.step_scoped or step + 1 >= self.ordinary_tool_round_limit
                or step in self.checkpoints or self.check_reminder_step is not None or self.check_finish is not None
                or self.tool_stall or any(row.get("retry_truncated_tool_stream") for row in self.steps.values())):
            return False
        check = required_check_report(self)
        if check is None:
            return policy == FOREGROUND_TOOL_CUTOFF_RETRY_POLICY
        return check["status"] in {"missing", "failed", "superseded", "inconsistent", "timed_out"}

    @property
    def reports_output_limit(self) -> bool:
        return (
            self.recognizes_empty_cutoff
            or self.opened.get("output_limit_redraft") in OUTPUT_LIMIT_REDRAFT_POLICIES
            or (self.category == "coding" and self.budget_id is not None and self.response_schema is None
                and self.opened.get("host_tool_validation") in GUARDED_OUTPUT_LIMIT_POLICIES)
        )

    @property
    def worker_reports_output_limit(self) -> bool:
        return self.category == "swarm-turn" and self.opened.get("host_tool_validation") in WORKER_OUTPUT_LIMIT_POLICIES

    @property
    def foreground_reports_output_limit(self) -> bool:
        return (self.stream_category == "coding" and self.step_scoped and not self.planning
                and self.response_schema is None
                and self.opened.get("host_tool_validation") in FOREGROUND_OUTPUT_LIMIT_POLICIES)

    @property
    def structured_reports_output_limit(self) -> bool:
        return (self.stream_category == "coding" and self.step_scoped
                and self.response_schema is not None
                and self.opened.get("host_tool_validation") in STRUCTURED_OUTPUT_LIMIT_POLICIES)

    @property
    def recognizes_empty_cutoff(self) -> bool:
        return self.foreground_reports_output_limit or self.worker_reports_output_limit

    @property
    def records_buffered_finish_reason(self) -> bool:
        return self.foreground_reports_output_limit or self.structured_reports_output_limit or (
            self.stream_category == "swarm-turn" and self.opened.get("record_buffered_finish_reason") is True
        )

    @property
    def final_redraft(self) -> tuple[int, str] | None:
        if self.tool_stall:
            return None
        output_redraft_policy = self.opened.get("output_limit_redraft")
        empty_limit = self.empty_synthesis_limit
        if output_redraft_policy not in OUTPUT_LIMIT_REDRAFT_POLICIES and empty_limit is None:
            return None
        for number, step in self.steps.items():
            if prompt := final_redraft_prompt(
                step, output_redraft_policy=output_redraft_policy, empty_limit=empty_limit,
                worker_signal=worker_synthesis_signal(self.opened.get("tool_limit_synthesis")),
                recognize_cutoff=self.recognizes_empty_cutoff,
                findings=number in self.findings_repairs,
            ):
                return number + 1, prompt
        return None

    def is_final_redraft(self, step: int) -> bool:
        return (redraft := self.final_redraft) is not None and redraft[0] == step

    @property
    def budget_id(self) -> str | None:
        return self.opened.get("budget_id")

    @property
    def pool_name(self) -> str | None:
        return self.opened.get("pool_name")

    @property
    def headless_pool_scope(self) -> bool:
        return self.opened.get("headless_pool_scope") is True

    @property
    def pool_cooldown_recovery(self) -> bool:
        return self.headless_pool_scope or self.opened.get("pool_cooldown_recovery") is True

    @property
    def headless_budget_route(self) -> MemberRoute | None:
        if self.interactive:
            return None
        if self.managed_budget_route is not None:
            return self.managed_budget_route
        return self.recorded_direct_budget_route

    @property
    def recorded_direct_budget_route(self) -> MemberRoute | None:
        """Return the direct route admitted by the foreground turn."""
        if self.direct_budget_route is not None:
            return self.direct_budget_route
        if self.interactive and (record := self.opened.get("budget_route")) and "openrouter_quote" not in record:
            return MemberRoute(**record)
        if (record := (self.headless_context_binding or {}).get("budget_route")) and "openrouter_quote" not in record:
            return MemberRoute(**record)
        return None

    @property
    def guarded_tool_cutoff_scope(self) -> bool:
        route = self.recorded_direct_budget_route
        return bool(self.stream_category == "coding" and self.budget_id and self.reports_output_limit
                    and self.response_schema is None and not self.planning and route and route.destination_revision)

    @property
    def budget_owner(self) -> str:
        return f"coding/{self.id}"

    def spend_owner_for_completion(self, key: str) -> str:
        return self.budget_owner

    def _check_headless_budget_choice(self, route: MemberRoute) -> None:
        if opening := self.opened.get("headless_route"):
            from wairu.sessions.swarm_routes import worker_grant

            choice = opening["choice"]
            if route.grant != worker_grant(choice["provider"], choice["model"], choice.get("effort")):
                raise ValueError("The budgeted route differs from the recorded direct route")

    @property
    def tracks_file_instructions(self) -> bool:
        version = self.opened.get("profile_version", self.version)
        return (
            self.stream_category == "coding" and "workspace_instructions" in self.opened
            and version in (FILE_INSTRUCTION_RECEIPT_VERSION, *_COMPACTION_VERSIONS, *_HEADLESS_CODING_VERSIONS)
        )

    @property
    def reactive_context(self) -> bool:
        return (self.headless_context or self.opened.get("profile_version", self.version) in _REACTIVE_VERSIONS
                or (self.stream_category == "swarm-turn" and self.opened.get("compaction", {}).get("reactive") is True))

    @property
    def direct_input_window(self) -> bool:
        return self.opened.get("direct_input_window") is True

    @property
    def max_context_retries(self) -> int:
        if self.stream_category == "coding":
            if self.headless_context:
                return self.opened.get("max_context_retries", 1)
            return self.opened.get("compaction", {}).get("max_context_retries", 1)
        if self.stream_category == "swarm-turn" and self.worker.engine is None:
            return self.opened.get("compaction", {}).get("max_context_retries", 1)
        return 1

    @property
    def retained_context_handoff_sequence(self) -> int | None:
        handoff = self.context_retry_handoff
        if handoff and handoff["sequence"] != (self.context_retry or {}).get("sequence"):
            return handoff["sequence"]
        return None

    def can_prepare_context_retry(self, step: int) -> bool:
        previous = self.context_retry
        if previous is None:
            return True
        refusal = self.last_context_rejection or {}
        return (self.context_retry_count < self.max_context_retries and not previous.get("target") and previous["step"] < step
                and previous["step"] in self.steps and refusal.get("request_not_sent") is True
                and "input_limit" in refusal.get("rejection", {}))

    @property
    def feedback_context_retry(self) -> bool:
        return self.headless_context or self.opened.get("compaction", {}).get("feedback_retry") == 1

    @property
    def worker_local_feedback_retry(self) -> bool:
        refusal = self.last_context_rejection or {}
        proof = refusal.get("rejection", {})
        return (self.stream_category == "swarm-turn" and self.worker.engine is None
                and refusal.get("request_not_sent") is True and "input_limit" in proof
                and proof.get("preparation_source") in (None, "tool_feedback"))

    def _has_compact_feedback_sources(self, step, projection, *, file_offload=False):
        from wairu.sessions.saved_search_reads import valid_search_projection

        if type(step) is not int or step < 1 or not isinstance(projection, dict) or not projection:
            return False
        for call_id, content in projection.items():
            saved = self.results.get(self.call_key(step - 1, call_id), {})
            result = saved.get("result", {})
            if not isinstance(content, str) or not saved.get("executed") or not (
                result.get("output_artifacts") or result.get("file_page") is True
                or (file_offload and (result.get("local_text_read") is True or result.get("compact_range_feedback") is True))
                or content == compact_mcp_feedback(result)
                or content == compact_search_feedback(result)
                or (result.get("workspace_search") is True
                    and valid_search_projection(self, step - 1, call_id, result, content))
            ):
                return False
        return True

    def _feedback_offload_record(self, body):
        step, projected = body.get("step"), body.get("feedback")
        original_bytes, projected_bytes = body.get("original_bytes"), body.get("projected_bytes")
        owner = body.get("reader") == "owner"
        files = body.get("saved_text_calls", [])
        measured = "serving" in body
        if (
            self.inflight is not None or self.closed
            or self.cancelled or self.archived or self.archive_request
            or not self._has_compact_feedback_sources(step, projected, file_offload=bool(files))
            or step in self.offloaded_feedback
            or (self.provider_attempt or {}).get("step") == step
            or (measured and ("reader" in body or not valid_serving_feedback(self, step, body["serving"])))
            or type(original_bytes) is not int or type(projected_bytes) is not int
            or not 0 < projected_bytes < original_bytes
            or "file_original_bytes" in body
            or sum(len(content.encode()) for content in projected.values()) != projected_bytes
            or ("reader" in body and (
                not owner or not self.final_shell_offload_allowed(step)
                or not all(successful_shell_feedback(self.results[self.call_key(step - 1, call_id)]["result"])
                           for call_id in projected)
            ))
        ):
            raise ValueError("Invalid recorded feedback offload")
        if "saved_text_calls" in body and (
            not (self.opened.get("offload_file_feedback") or (measured and (
                saved_text_reads_enabled(self.coding_rolling_policy) or worker_saved_text_enabled(self)
            )))
            or owner or not isinstance(files, list)
            or not 1 <= len(files) <= MAX_SAVED_TEXT_READS
            or any(not isinstance(call_id, str) for call_id in files) or len(set(files)) != len(files)
            or not set(files) <= projected.keys()
        ):
            raise ValueError("Invalid recorded file feedback offload")
        file_original_bytes = 0
        for call_id in files:
            candidate = offloaded_file_feedback(self, step, call_id, serving=measured)
            if candidate is None or candidate[1] != projected[call_id]:
                raise ValueError("Invalid recorded file feedback offload")
            file_original_bytes += len(candidate[0].encode())
        shell_calls = projected.keys() - set(files)
        if shell_calls and (not (self.opened.get("offload_shell_feedback") or measured) or not all(
            self._has_complete_shell_output(step - 1, call_id, all_streams=owner) for call_id in shell_calls
        )):
            raise ValueError("Invalid recorded shell feedback offload")
        shell_original_bytes = original_bytes - file_original_bytes
        if files and (shell_original_bytes < 0 or bool(shell_original_bytes) != bool(shell_calls)):
            raise ValueError("Invalid original file feedback byte count")
        return {**body, **({"file_original_bytes": file_original_bytes} if files else {})}

    def can_compact_tool_annotations(self, step: int, kind: str) -> bool:
        preflight = self.last_preflight or {}
        enabled = self.opened.get("compact_tool_annotations")
        eligible = (
            (self.interactive and not self.budget_id and not self.reactive_context and enabled is not False)
            or (enabled is True and not self.context_rejections.get(step))
        )
        if not (
            eligible and not self.planning and self.tool_schema_recovery is None
            and self.inflight is None and preflight.get("step") == step
            and self.pending_provider_retry is None and not (self.provider_attempt or {}).get("owner_retry_sequence")
            and step not in self.steps
        ):
            return False
        if kind == REQUEST_TOOL_COMPACTION:
            attempt = self.provider_attempt or {}
            return (
                enabled is True and step == 0 and preflight.get("context_source") == "chat_request"
                and attempt.get("step") == step and self.last_preflight_sequence > attempt["sequence"]
            )
        return (
            not preflight.get("context_source") and step in self.compact_feedback
            and preflight.get("compacted_feedback") is True
            and (self.last_preflight_sequence or 0) > self.compact_sequences[step]
        )

    def _has_complete_shell_output(self, step, call_id, *, all_streams=False):
        result = self.results[self.call_key(step, call_id)]["result"]
        artifacts = result.get("output_artifacts", {})
        covered = all if all_streams else any
        return result.get("tool_name") == "run_command" and bool(artifacts) and covered(
            record.get("artifact_id") and record["observed_bytes"] == record["retained_bytes"]
            for record in artifacts.values()
        )

    def final_shell_offload_allowed(self, step):
        return self.opened.get("offload_shell_feedback") == FINAL_SHELL_OFFLOAD_POLICY and (
            step == self.tool_round_limit or self.tool_stall is not None
        )

    def require_context_retry_member(self, spending, step):
        retry = self.context_retry
        if retry and retry["step"] == step:
            rejected = self.last_context_rejection["rejection"]
            if any(spending[key] != rejected[key] for key in ("provider", "instance", "model")):
                raise ValueError("The context retry reply came from a different pool member")

    @property
    def image_limits(self):
        compaction = self.opened.get("compaction", {})
        count, size = compaction.get("max_request_images"), compaction.get("max_encoded_image_bytes")
        return {"max_count": count, "max_encoded_bytes": size} if count is not None or size is not None else None

    @property
    def active_handoff(self) -> dict | None:
        return (self.context_pressure or {}).get("handoff") or self.opened.get("history_handoff")

    @property
    def headless_task_profile(self) -> bool:
        return self.opened.get("headless_prompt_version") in HEADLESS_TASK_PROMPT_VERSIONS

    @property
    def task_policy(self) -> dict | None:
        if self.headless_task_profile and self.headless_prompt is not None:
            return self.headless_prompt["task_policy"]
        return self.opened.get("task_policy")

    @property
    def instruction_captures(self) -> list[dict[str, Any]]:
        return [
            self.opened["workspace_instructions"],
            *(event["capture"] for event in self.instruction_activations.values()),
        ]

    def call_key(self, step: int | None, call_id: str) -> str:
        if not self.step_scoped:
            return call_id
        if type(step) is not int or step < 0:
            raise ValueError("Missing model step in a coding call receipt")
        return f"{step}/{call_id}"

    async def add_call(self, kind: str, step: int, wire_id: str, **body: Any) -> None:
        if self.step_scoped:
            body["step"] = step
        await self.add(kind, self.call_key(step, wire_id), **body)

    def can_pair_whole_file_read(self, key: str) -> bool:
        return (self.stream_category == "coding" and self.repeatable_file_reads
                and not any(self.opened.get(flag) for flag in ("editor_buffer_guard", "editor_edit_handoff", "editor_patch"))
                and all(key not in table for table in (self.requests, self.approvals, self.effects, self.results)))

    def _admit_whole_file_read(self, db, key: str) -> None:
        from wairu.sessions.turn_cancellation import require_no_cancel

        if not self.can_pair_whole_file_read(key):
            raise JournalConflict("The local file read is no longer fresh")
        if self.cancellation_enabled:
            require_no_cancel(db, self.workspace, self.id, "effect.started")
            if self.opened.get("headless_pause"):
                require_no_pause(db, self.workspace, self.id)

    async def check_whole_file_read(self, step: int, call_id: str) -> None:
        """Check admission before reading, without writing an incomplete receipt."""
        if self.cancellation_enabled:
            key = self.call_key(step, call_id)

            def check():
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    self._admit_whole_file_read(db, key)

            await asyncio.to_thread(check)

    async def settle_whole_file_read(self, step: int, call: dict, proof: dict, body: dict) -> None:
        """Publish both receipts for a completed local read in one transaction."""
        call_id = call["id"]
        key = self.call_key(step, call_id)
        binding = proof.get("local_whole_file_read", {})
        result = body["result"]
        if (not self.can_pair_whole_file_read(key) or call["name"] != "read_file"
                or call not in self.steps.get(step, {}).get("calls", ())
                or proof.keys() != {"local_whole_file_read"} or binding.keys() != {"scope_sha256", "arguments_sha256"}
                or not _valid_digest(binding["scope_sha256"])
                or binding["arguments_sha256"] != contract_digest(call["arguments"])
                or body.get("executed") is not True or body.get("pending") is not None
                or result.get("tool_name") != "read_file" or result.get("call_id") != call_id):
            raise ValueError("The result does not belong to a fresh, scoped whole-file read")
        events = [
            (f"effect.started/{key}", "effect.started", {"step": step, "call_id": call_id, "proof": proof}),
            (f"tool.result/{key}", "tool.result", {**body, "step": step}),
        ]

        sequences = await self.record_group(events, before_insert=lambda db: self._admit_whole_file_read(db, key))
        for (_, kind, payload), sequence in zip(events, sequences, strict=True):
            self._apply(kind, payload, sequence)
            if self._on_receipt is not None:
                self._on_receipt(self.id, kind, payload, sequence)

    def _valid_managed_review(self, body):
        if not self.step_scoped or self.stream_category != "coding" or self.planning:
            return False
        step, wire = body.get("step"), body["call_id"]
        call = next((row for row in self.steps.get(step, {}).get("calls", ())
                     if row["id"] == wire and row["name"] == START_MANAGED_JOB), None)
        return call is not None and valid_review(body["managed_job"], recorded_job_id(self.id, step, wire), call["arguments"])

    def _swarm_job_launch(self, body):
        from wairu.sessions.swarm_job_launch import read_review_launch

        step, wire = body.get("step"), body.get("call_id")
        call = next((row for row in self.steps.get(step, {}).get("calls", ())
                     if row["id"] == wire and row["name"] in SWARM_JOB_START_TOOLS), None)
        return read_review_launch(self, step, call, body.get("swarm_job")) if call else None

    def _swarm_steering(self, body):
        from wairu.sessions.swarm_job_control import read_steering_review

        step, wire = body.get("step"), body.get("call_id")
        call = next((row for row in self.steps.get(step, {}).get("calls", ())
                     if row["id"] == wire and row["name"] == STEER_SWARM), None)
        return read_steering_review(self, step, call, body.get("swarm_message")) if call else None

    async def approval(
        self, call_id: str, approved: bool, preview: Any, *, step: int = 0, index_job: dict | None = None,
        managed_job: dict | None = None,
    ) -> None:
        files = getattr(preview, "files", None)
        key = self.call_key(step, call_id)
        previous = self.approvals.get(key)
        diff = getattr(preview, "diff", None)
        decision = {
            **({"step": step} if self.step_scoped else {}),
            "call_id": call_id,
            "approved": approved,
            "file": {
                "path": preview.path,
                "before": preview.revision,
                "after": preview.proposed_revision,
            }
            if preview and files is None
            else None,
            **({"files": files} if files is not None else {}),
            **({"index_job": index_job} if index_job is not None else {}),
            **({"managed_job": managed_job} if managed_job is not None else {}),
            **({"diff": diff} if not self.interactive and isinstance(diff, str)
               and len(diff.encode()) <= SAVED_EDIT_DIFF_LIMIT and (previous is None or "diff" in previous) else {}),
        }
        if previous is not None:
            if decision != previous:
                raise UnsettledTurn(
                    "approval_changed",
                    "The preview or approval decision changed before execution",
                )
            return
        await self.add("approval.decided", key, **decision)

    async def _offer_approval(self, call, step, preview, *, index_job=None, managed_job=None,
                              swarm_job=None, swarm_message=None, review_arguments=None, swarm_routes_sha256=None):
        key = self.call_key(step, call["id"])
        identity = {"turn_id": self.id, "step": step, "call_id": call["id"]}
        files = getattr(preview, "files", None)
        request = {
            **identity, "request_id": contract_digest(identity),
            "tool": call["name"], "arguments_sha256": contract_digest(call["arguments"]),
            "file": {
                "path": preview.path, "before": preview.revision, "after": preview.proposed_revision,
            } if preview and files is None else None,
            **({"files": files} if files is not None else {}),
            **({"index_job": index_job} if index_job is not None else {}),
            **({"managed_job": managed_job} if managed_job is not None else {}),
            **({"swarm_job": swarm_job} if swarm_job is not None else {}),
            **({"swarm_message": swarm_message} if swarm_message is not None else {}),
            **({"review_arguments": review_arguments} if review_arguments is not None else {}),
            **({"swarm_routes_sha256": swarm_routes_sha256} if swarm_routes_sha256 is not None else {}),
            "diff": preview.diff if preview else None,
        }
        if saved := self.requests.get(key):
            if {k: v for k, v in saved.items() if k != "sequence"} != request:
                raise UnsettledTurn("approval_changed", "The recorded approval or its preview changed")
        else:
            await self.add("approval.requested", key, **request)
        return self.requests[key], saved is not None

    def _reviewed_call(self, request):
        step = request["step"]
        identity = {"turn_id": self.id, "step": step, "call_id": request["call_id"]}
        if request.get("turn_id") != self.id or request.get("request_id") != contract_digest(identity):
            return None
        return next((call for call in self.steps.get(step, {}).get("calls", ())
                     if call["id"] == request["call_id"] and call["name"] == request["tool"]
                     and contract_digest(call["arguments"]) == request["arguments_sha256"]), None)

    def private_council_approval_cursor(self, step, call) -> int | None:
        scope = self.opened.get("private_council_scope", {})
        if (not self.step_scoped or self.stream_category != "coding" or "launch" not in scope
                or self.closed or self.cancelled or self.archive_request
                or call not in self.steps.get(step, {}).get("calls", ())):
            return None
        key = self.call_key(step, call["id"])
        decision = self.approvals.get(key, {})
        sequence = self.approval_sequences.get(key)
        if (call["name"] != "agent_council" or decision.get("approved") is not True
                or sequence is None or sequence <= self.step_sequences.get(step, sequence)):
            return None
        if request := self.requests.get(key):
            if self._reviewed_call(request) != call or not self._matches_review_decision(request, decision, sequence):
                return None
        return sequence

    def private_council_review_request(self, step, call) -> dict | None:
        scope = self.opened.get("private_council_scope", {})
        if (not self.interactive or not self.step_scoped or self.stream_category != "coding"
                or "launch" not in scope or scope["automatic"] or call["name"] != "agent_council"
                or self.closed or self.cancelled or self.archive_request):
            return None
        request = self.requests.get(self.call_key(step, call["id"]))
        return request if request is not None and self._reviewed_call(request) == call else None

    @staticmethod
    def _matches_review_decision(request, decision, sequence):
        return (
            type(decision.get("approved")) is bool and type(decision.get("reviewed_at")) is int
            and request["sequence"] <= decision["reviewed_at"] < sequence
            and all(decision.get(key) == request.get(key) for key in (
                "request_id", "file", "files", "index_job", "managed_job", "swarm_job", "swarm_message",
            ))
        )

    async def headless_approval(self, call, step, preview, *, review_arguments=None, **bindings):
        request, _ = await self._offer_approval(call, step, preview, review_arguments=review_arguments, **bindings)
        key = self.call_key(step, call["id"])
        while key not in self.approvals:
            rows = await asyncio.to_thread(self._headless_approval_snapshot)
            if not self._adopt_approval_rows(request, rows):
                await asyncio.sleep(0.15)
        return self.approvals[key]["approved"]

    def _approval_number(self, key: str) -> int:
        """Number offers in conversation append order, including stale and resolved offers."""
        with self.journal.transaction() as db:
            positions, scope = conversation_positions(db, self.workspace, self.parent)
            number = db.execute(f"""
                WITH history AS ({positions})
                SELECT count(*) FROM history AS h
                JOIN events AS e ON e.stream=h.stream AND e.seq=h.seq
                WHERE e.kind='approval.requested'
                  AND h.position <= (
                      SELECT target.position FROM history AS target
                      JOIN events AS offer ON offer.stream=target.stream AND offer.seq=target.seq
                      WHERE offer.stream=? AND offer.command=? AND offer.kind='approval.requested'
                  )
            """, (*scope, self.id, f"approval.requested/{key}")).fetchone()[0]
        if number == 0:
            raise UnsettledTurn("approval_changed", "The approval is missing from its recorded conversation")
        return number

    async def interactive_approval(self, call, step: int, preview, prompt, *, index_job=None, managed_job=None,
                                   swarm_job=None, swarm_message=None, workspace_edits=False, shell_profile=None,
                                   context=None, review_arguments=None, swarm_routes_sha256=None) -> bool:
        request, saved = await self._offer_approval(call, step, preview, index_job=index_job, managed_job=managed_job,
                                                    swarm_job=swarm_job, swarm_message=swarm_message,
                                                    review_arguments=review_arguments,
                                                    swarm_routes_sha256=swarm_routes_sha256)
        key = self.call_key(step, call["id"])
        if key in self.approvals:
            return self.approvals[key]["approved"]
        if shell_profile is not None and not saved:
            grant = await asyncio.to_thread(
                matching_shell_grant, self.journal, self.workspace, self.parent, request["arguments_sha256"], shell_profile,
            )
            if grant is not None:
                try:
                    await asyncio.to_thread(
                        decide_interactive_approval, self.journal, self.workspace, self.id, self.parent,
                        request["request_id"], self.tail, True, source=SHELL_GRANT_SOURCE, shell_grant=grant,
                    )
                except (JournalConflict, ShellGrantExpired):
                    pass
                if await self.adopt_approval_decision(request):
                    return self.approvals[key]["approved"]
        can_remember = shell_profile is not None and _reviewed_shell_command(self, request) is not None
        if context is not None:
            context.can_remember_shell = can_remember
        permitted = workspace_edits and not saved and workspace_edit_review(self, request)
        if permitted:
            task = asyncio.get_running_loop().create_future()
            task.set_result(True)
        else:
            if context is not None:
                context.recorded_number = await asyncio.to_thread(self._approval_number, key)
            task = asyncio.create_task(prompt())
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=0.1)
                prompt_error = None
                if done:
                    remember_profile = shell_profile if can_remember and getattr(context, "remember_shell", False) else None
                    try:
                        await asyncio.to_thread(
                            decide_interactive_approval, self.journal, self.workspace, self.id,
                            self.parent, request["request_id"], self.tail, task.result(),
                            source=WORKSPACE_EDIT_PERMISSION if permitted else None,
                            denial_reason=getattr(context, "denial_reason", None),
                            remember_shell_profile=remember_profile,
                        )
                    except JournalConflict:
                        # A second client can commit while the prompt was open.
                        pass
                    except UnsettledTurn as exc:
                        prompt_error = exc
                if await self.adopt_approval_decision(request):
                    return self.approvals[key]["approved"]
                if done:
                    if prompt_error is not None:
                        raise prompt_error
                    raise UnsettledTurn("approval_changed", "The approval had no durable decision")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _headless_approval_snapshot(self) -> list[dict[str, Any]]:
        """Read the pause fence and the next scoped event from one snapshot."""
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            require_no_pause(db, self.workspace, self.id)
            return self.journal.events_in(db, self.workspace, self.category, self.id, after=self.tail, limit=1)

    def _adopt_approval_rows(self, request: dict, rows: list[dict[str, Any]]) -> bool:
        """Adopt the exact matching next approval decision once."""
        if not rows:
            return False
        event = rows[0]
        if event["kind"] != "approval.decided" or event["body"].get("request_id") != request["request_id"]:
            raise UnsettledTurn("approval_changed", "The pending approval boundary changed")
        self.tail = event["seq"]
        self._apply(event["kind"], event["body"], event["seq"])
        return True

    async def adopt_approval_decision(self, request: dict) -> bool:
        """Advance past a decision that another client recorded at this offer."""
        rows = await asyncio.to_thread(
            self.journal.events, self.workspace, self.category, self.id, after=self.tail, limit=1,
        )
        return self._adopt_approval_rows(request, rows)

    def pending_approval_requests(self) -> Iterator[dict]:
        if not (self.closed or self.archive_request or self.cancelled):
            yield from (request for key, request in self.requests.items()
                        if key not in self.approvals and key not in self.results)

    def check_pending(self, *, allow_saved_completion: bool = False) -> None:
        if self.cancelled:
            raise UnsettledTurn("turn_cancelled", "Complete cancellation recovery before starting another turn")
        if self.context_retry_stop:
            raise UnsettledTurn("context_recovery_stopped", self.context_retry_stop["reason"])
        if self.inflight is not None and not (allow_saved_completion and self.recoverable_provider_attempt):
            raise UnsettledTurn(
                "provider_outcome_unknown",
                f"Model step {self.inflight + 1} started without a response receipt",
            )
        if self.session_hook == "session_hook.started":
            raise UnsettledTurn("outcome_unknown", "Session hook started without a result receipt")

    @property
    def recoverable_provider_attempt(self) -> dict[str, Any] | None:
        attempt = self.provider_attempt
        if not attempt or not attempt.get("completion") or self.closed or self.archive_request:
            return None
        retry = self.pending_provider_retry
        if self.inflight == attempt["step"] or (retry and retry["attempt_sequence"] == attempt["sequence"]):
            return attempt
        return None

    @property
    def provider_retry_eligible(self) -> bool:
        if (
            self.inflight is None or self.closed or self.cancelled or self.archive_request or self.archived
            or self.context_retry_stop or not (self.provider_attempt or {}).get("replay_pin")
        ):
            return False
        previous = self.steps.get(self.inflight - 1)
        if self.inflight == 0:
            return bool(self.initial_input and not self.steps)
        if previous and not previous["calls"]:
            return bool((self.is_response_repair(self.inflight) or self.is_final_redraft(self.inflight)
                         or self.inflight in self.findings_repairs
                         or self.inflight == self.check_reminder_step
                         or self.inflight == self.before_completion
                         or self.inflight - 1 in self.checkpoints
                         or previous.get("tool_rejection", {}).get("repair"))
                        and previous.get("history")) or bool(
                ((self.steering_enabled and self.steering_steps.get(self.inflight))
                 or self.participant_steps.get(self.inflight))
                and previous.get("history") and not previous.get("tool_round_rejected")
            )
        return bool(previous and previous["calls"] and all(
            self.call_key(previous["step"], call["id"]) in self.results for call in previous["calls"]
        ))

    def authorize_provider_retry(self, observed_sequence: int) -> dict[str, Any]:
        """Retire an unanswered attempt under the coordinator lease."""
        with self.claim():
            self.load()
            return asyncio.run(self.authorize_coordinated_provider_retry(observed_sequence))

    def buffered_unsent_route(self, attempt):
        if binding := attempt.get("buffered_retry_route"):
            from wairu.sessions.swarm_routes import MemberRoute

            return MemberRoute(**binding)
        return None

    def buffered_unsent_retry_scope(self) -> bool:
        attempt = self.provider_attempt or {}
        completion = attempt.get("completion") or {}
        return (
            self.provider_retry_eligible and self.buffered_unsent_route(attempt) is not None
            and bool(completion) and not any(completion.get(key) for key in ("stream", "tool_stream", "spend"))
            and attempt.get("owner_retry_sequence") is None
            and not any(retry.get("source") == "buffered_unsent" for retry in self.provider_retries.values())
        )

    def _unsent_scope_in(self, db, attempt, *, certified):
        from wairu.sessions.recorded_provider import provider_outcomes_in, recorded_buffered_no_send

        route = self.buffered_unsent_route(attempt)
        if not route or not route.destination_revision:
            return None
        saved = provider_outcomes_in(db, self.id, attempt_sequence=attempt["sequence"], step=attempt["step"])
        # Older worker retry events were authorized with the typed exception in memory.
        return recorded_buffered_no_send(saved, route.instance, route.model, certified=certified)

    def buffered_unsent_scope_in(self, db):
        if self.buffered_unsent_retry_scope():
            return self._unsent_scope_in(db, self.provider_attempt, certified=True)
        return None

    async def authorize_buffered_unsent_retry(self, observed_sequence: int) -> bool:
        if observed_sequence != self.tail or not self.buffered_unsent_retry_scope():
            return False
        attempt = self.provider_attempt

        def observe():
            with self.journal.transaction() as db:
                return self.buffered_unsent_scope_in(db)

        if (scope := await asyncio.to_thread(observe)) is None:
            return False

        def fence(db):
            if self.buffered_unsent_scope_in(db) != scope:
                raise JournalConflict("The original unsent provider observation changed before retry")

        await self.add(
            "attempt.buffered_unsent_retry", str(observed_sequence), step=attempt["step"],
            attempt_sequence=attempt["sequence"], replay_pin=attempt["replay_pin"],
            observed_sequence=observed_sequence, transport_scope=scope, certified=True, before_insert=fence,
        )
        return True

    def pending_openrouter_reply_in(self, db) -> str | None:
        if self.category == "coding" and self.managed_budget_route and (attempt := self.recoverable_provider_attempt):
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(self.journal, self.workspace)
            return ledger.openrouter_native_completion_state_in(
                db, self.budget_id, self.budget_owner, attempt["completion"]["key"],
            )
        return None

    def pending_card_reply_in(self, db) -> str | None:
        if self.budget_id and self.managed_budget_route is None and (attempt := self.recoverable_provider_attempt):
            from wairu.sessions.spending import BudgetLedger

            binding = attempt["completion"]
            if binding.get("spend") and binding.get("stream"):
                key = binding["key"]
                ledger = BudgetLedger(self.journal, self.workspace)
                return ledger.card_native_completion_state_in(db, self.budget_id, self.spend_owner_for_completion(key), key)
        return None

    @property
    def allows_owner_retry_timeout(self) -> bool:
        return self.category == "coding" and not self.budget_id and not self.pool_name

    def _supports_retry_timeout(self, value) -> bool:
        return self.allows_owner_retry_timeout and type(value) is int and 0 < value <= 2**31 - 1

    def recorded_retry_read_timeout(self, observed_sequence: int, seconds: int) -> dict[str, Any] | None:
        """Recover an exact transport authorization, including a lost amendment reply."""
        at = self.retry_transport_reviews.get(observed_sequence, observed_sequence)
        receipt = self.provider_retries.get(at)
        if receipt is None or receipt.get("source") is not None or "http_read_timeout" not in receipt:
            return None
        if receipt["http_read_timeout"] != seconds:
            raise JournalConflict("The reviewed authorization already has a different read timeout")
        return _public_provider_retry(receipt)

    def provider_retry_receipt(self, at: int, *, http_read_timeout: int | None = None) -> dict[str, Any] | None:
        if http_read_timeout is not None:
            return self.recorded_retry_read_timeout(at, http_read_timeout)
        if (retry := self.provider_retries.get(at)) and retry.get("source") is None:
            return _public_provider_retry(retry)
        return None

    async def authorize_coordinated_provider_retry(
        self, observed_sequence: int, *, http_read_timeout: int | None = None,
    ) -> dict[str, Any]:
        """Authorize one resend after loading the turn under a held coordinator lease."""
        parent = self.opened.get("parent_session", "")
        if self.parent and self.parent != parent:
            raise ValueError("This turn belongs to a different interactive session")
        self.parent = parent
        if http_read_timeout is not None:
            if not self._supports_retry_timeout(http_read_timeout):
                raise ValueError("A read-timeout override requires an unguarded direct coding turn and positive seconds")
            if receipt := self.recorded_retry_read_timeout(observed_sequence, http_read_timeout):
                return receipt
            pending = self.pending_provider_retry
            if pending and pending.get("source") is None and observed_sequence == self.tail:
                if "http_read_timeout" not in pending:
                    await self.add(
                        "attempt.retry_transport", str(pending["sequence"]), retry_sequence=pending["sequence"],
                        observed_sequence=observed_sequence, http_read_timeout=http_read_timeout,
                    )
                elif pending["http_read_timeout"] != http_read_timeout:
                    raise ValueError("The pending retry already has a different read timeout")
                return _public_provider_retry(self.pending_provider_retry)
        if observed_sequence not in self.provider_retries:
            if self.tail != observed_sequence:
                raise JournalConflict("Turn changed. Inspect its current through_seq.")
            if not self.provider_retry_eligible:
                raise ValueError("No unanswered model step with a verifiable saved input")
            attempt = self.provider_attempt
            assert attempt is not None

            def check_pending_reply(db):
                from wairu.sessions.stored_response import stored_response_in

                if stored_response_in(db, self.id, attempt):
                    raise ValueError("OpenAI accepted this request. Resume to look up the original reply.")
                if self.pending_openrouter_reply_in(db):
                    raise ValueError("The OpenRouter reply is saved. Resume to verify its original charge.")
                if self.pending_card_reply_in(db):
                    raise ValueError("The native reply is saved. Resume to verify its original charge.")

            await self.add(
                "attempt.owner_retry", str(observed_sequence), step=self.inflight,
                attempt_sequence=attempt["sequence"], replay_pin=attempt["replay_pin"],
                observed_sequence=observed_sequence, before_insert=check_pending_reply,
                **({"http_read_timeout": http_read_timeout} if http_read_timeout is not None else {}),
            )
        if (http_read_timeout is not None
                and (self.provider_retries[observed_sequence].get("source") is not None
                     or self.provider_retries[observed_sequence].get("http_read_timeout") != http_read_timeout)):
            raise ValueError("Inspect the current retry cursor before setting its read timeout")
        return _public_provider_retry(self.provider_retries[observed_sequence])

    def idle_retry_used(self) -> bool:
        """Whether the turn already spent its one automatic idle resend."""
        return any(retry.get("source") == "stream_idle" for retry in self.provider_retries.values())

    def idle_retry_scope(
        self, *, step: int, attempt_sequence: int, replay_pin: str | None,
        observed_sequence: int, cursor: int,
    ) -> bool:
        """Shared stream-idle resend scope for the guard and the reducer.

        True only for an opt-in, headless direct coding turn — no budget,
        pool, swarm or parent — whose in-flight attempt is a native stream
        bound to the observed cursor by a verifiable replay pin, when this
        turn has not spent its one automatic idle resend and no resend was
        already recorded for this step. The protected control fence
        (closed, cancelled, paused, archived, stopped context retries)
        stays inside ``provider_retry_eligible``.
        """
        attempt = self.provider_attempt or {}
        completion = attempt.get("completion") or {}
        return (
            self.stream_category == "coding"
            and not self.parent
            and (self.opened or {}).get("headless_retry_idle_once") is True
            and not self.budget_id and not self.pool_name and not (self.opened or {}).get("swarm_scope")
            and self.provider_retry_eligible
            and not attempt.get("stored_response_route")
            and bool(attempt.get("replay_pin")) and replay_pin == attempt.get("replay_pin")
            and attempt.get("sequence") == attempt_sequence
            and attempt.get("step") == step
            and bool(completion) and (completion.get("stream") or completion.get("tool_stream"))
            and observed_sequence == cursor
            and not self.idle_retry_used()
            and not any(retry["step"] == step for retry in self.provider_retries.values())
        )

    async def authorize_idle_provider_retry(self, observed_sequence: int) -> dict[str, Any]:
        """Authorize the opt-in automatic resend after a verified idle expiry.

        Runs under the live coordinator: the turn state is already loaded and
        the expiry was observed in this process, so this shares the exact
        cursor, replay-pin and saved-completion checks of the coordinated
        owner resend while persisting a distinct ``attempt.idle_retry``
        receipt whose admission the reducer alone re-validates.
        """
        if self.idle_retry_used():
            raise ValueError("The automatic stream-idle retry was already authorized for this turn")
        if observed_sequence not in self.provider_retries:
            if self.tail != observed_sequence:
                raise JournalConflict("Turn changed. Inspect its current through_seq.")
            attempt = self.provider_attempt
            # Refuse before any write: an inadmissible authorization must
            # never append an event the reducer would reject, so the
            # journal stays readable for the manual recovery offer.
            if (
                attempt is None or self.inflight is None
                or not self.idle_retry_scope(
                    step=self.inflight, attempt_sequence=attempt["sequence"],
                    replay_pin=attempt.get("replay_pin"), observed_sequence=observed_sequence,
                    cursor=self.tail,
                )
            ):
                raise ValueError("No opt-in automatic stream-idle resend is admissible for this turn")

            def check_pending_reply(db):
                if self.pending_openrouter_reply_in(db):
                    raise ValueError("The OpenRouter reply is saved. Resume to verify its original charge.")

            await self.add(
                "attempt.idle_retry", str(observed_sequence), step=self.inflight,
                attempt_sequence=attempt["sequence"], replay_pin=attempt["replay_pin"],
                observed_sequence=observed_sequence, before_insert=check_pending_reply,
            )
        return _public_provider_retry(self.provider_retries[observed_sequence])

    def throttle_retry_used(self, step: int) -> bool:
        return any(retry.get("source") == "rate_limit" and retry["step"] == step for retry in self.provider_retries.values())

    def provider_no_send_source(self, db=None) -> str | None:
        """Check dispatch evidence for the current attempt, including after cancellation."""
        attempt = self.provider_attempt
        if self.category != "coding" or not attempt or self.inflight is None or attempt["step"] != self.inflight:
            return None
        completion = attempt.get("completion") or {}
        budget = self.budget_id if completion.get("spend") else None
        if not (budget or attempt.get("capacity_queue") or self.buffered_unsent_retry_scope()):
            return None

        def check(reader):
            if budget:
                from wairu.sessions.spending import BudgetLedger

                ledger = BudgetLedger(self.journal, self.workspace)
                key = completion["key"]
                attempts = self.pool.attempt_ids(key) if self.pool else [key]
                try:
                    admitted = ledger.has_admission(reader, budget, attempts)
                except ValueError:
                    # An unavailable budget is not evidence about the request.
                    return None
                return None if admitted else "spend_ledger"
            from wairu.sessions.swarm_scheduling import queued_before_dispatch

            if attempt.get("capacity_queue") and queued_before_dispatch(reader, self.workspace, self.id, attempt["sequence"]):
                return "capacity_queue"
            if self.buffered_unsent_scope_in(reader):
                return "buffered_unsent"
            return None

        if db is not None:
            return check(db)
        with self.journal.transaction() as reader:
            reader.execute("BEGIN")
            return check(reader)

    async def recover_unsent_provider_attempt(self) -> bool:
        """Retire a proved no-send under the recovered turn's coordinator lease."""
        if not self.provider_retry_eligible or not (source := await asyncio.to_thread(self.provider_no_send_source)):
            return False
        if source == "buffered_unsent":
            return await self.authorize_buffered_unsent_retry(self.tail)
        attempt = self.provider_attempt

        def verify_no_send(db):
            if self.provider_no_send_source(db) != source:
                raise JournalConflict("The provider attempt's no-send proof changed")

        kind = "attempt.undispatched_retry" if source == "spend_ledger" else "attempt.capacity_retry"
        await self.add(
            kind, str(self.tail), step=self.inflight, attempt_sequence=attempt["sequence"],
            replay_pin=attempt["replay_pin"], observed_sequence=self.tail, before_insert=verify_no_send,
            **({"http_read_timeout": attempt["http_read_timeout"]}
               if source == "capacity_queue" and "http_read_timeout" in attempt else {}),
        )
        return True

    def provider_recovery_status(self, db=None) -> dict[str, Any]:
        """Project a journal observation without exposing the pinned provider request."""
        recovery = None
        if not (self.closed or self.cancelled or self.archive_request or self.archived):
            if retry := self.pending_provider_retry:
                recovery = {"state": "authorized", "step": retry["step"], "attempt_sequence": retry["attempt_sequence"],
                            "authorization_sequence": retry["sequence"], "retry_eligible": False,
                            **({"source": retry["source"]} if "source" in retry else {}),
                            **({"http_read_timeout": retry["http_read_timeout"]} if "http_read_timeout" in retry else {}),
                            **({"held_attempt": retry["held_attempt"]} if "held_attempt" in retry else {}),
                            **({"retry_at_ms": retry["retry_at_ms"]} if retry.get("source") == "rate_limit" else {})}
            elif self.inflight is not None and self.provider_attempt is not None:
                stored = self.has_stored_response(db)
                source = self.provider_no_send_source(db) if self.provider_retry_eligible else None
                state = {"capacity_queue": "capacity_queued", "spend_ledger": "unadmitted",
                         "buffered_unsent": "not_sent"}.get(source, "openai_response_accepted" if stored else "unsettled")
                recovery = {"state": state, "step": self.inflight,
                            "attempt_sequence": self.provider_attempt["sequence"],
                            "retry_eligible": self.provider_retry_eligible and source is None and not stored,
                            **({"source": source} if source == "buffered_unsent" else {}),
                            **({"http_read_timeout": self.provider_attempt["http_read_timeout"]}
                               if "http_read_timeout" in self.provider_attempt else {})}
        if recovery and self.lite_pool_input_refusals:
            from wairu.sessions.pool_input import input_refusal_status

            refusal = next(reversed(self.lite_pool_input_refusals.values()))
            recovery["pool_input_preflight"] = input_refusal_status(refusal)
        return {"turn_id": self.id, "through_seq": self.tail, "recovery": recovery}

    def has_stored_response(self, db=None):
        from wairu.sessions.stored_response import stored_response_in

        attempt = self.provider_attempt
        if not attempt or not attempt.get("stored_response_route"):
            return False
        if db is not None:
            return stored_response_in(db, self.id, attempt) is not None
        with self.journal.transaction() as reader:
            return stored_response_in(reader, self.id, attempt) is not None

    def attempt_key(self, step: int) -> str:
        generation = (
            self.rejections.get(step, 0) + self.context_rejections.get(step, 0)
            + self.input_refusals.get(step, 0)
        )
        key = f"{step}/{generation}" if generation else str(step)
        retry = self.last_provider_retry
        if retry and retry["step"] == step:
            source = {"capacity_queue": "capacity", "spend_ledger": "unsent", "rate_limit": "throttle"}.get(
                retry.get("source"), "owner",
            )
            return f"{key}/{source}/{retry['sequence']}"
        return key

    @property
    def last_provider_retry(self) -> dict[str, Any] | None:
        return next(reversed(self.provider_retries.values()), None)

    @property
    def output_directory(self) -> Path:
        return artifact_directory(self.journal.path, self.id)

    @property
    def output_reader_enabled(self) -> bool:
        return self.step_scoped and self.opened.get("output_reader") in _OUTPUT_READERS

    @property
    def flat_output_reader_enabled(self) -> bool:
        return self.opened.get("output_reader") == FLAT_SEARCH_OUTPUT_READER_VERSION

    @property
    def shell_output_excerpt(self) -> bool:
        return self.opened.get("shell_output_excerpt") == SHELL_OUTPUT_EXCERPT_VERSION

    def output_records(self) -> Iterator[dict[str, Any]]:
        for _, record in self.output_receipts():
            yield record

    def output_receipts(self):
        for key, event in self.results.items():
            result = event["result"]
            if not event["executed"] or not result["success"]:
                continue
            if artifact := result.get("mcp_output") or result.get("mcp_inline_output"):
                yield self.result_sequences[key], {
                    **artifact, "stream": "mcp", "tool": result["tool_name"], "label": f"{result['tool_name']}.json",
                    "step": event.get("step"), "call_id": result["call_id"],
                }
            if result["tool_name"] != "run_command":
                continue
            for name, record in result.get("output_artifacts", {}).items():
                yield self.result_sequences[key], {
                    **record, "stream": name, "step": event.get("step"), "call_id": result["call_id"],
                }

    def _output_record(self, artifact_id: str, *, streams=None):
        for record in self.output_records():
            if record.get("artifact_id") == artifact_id and (streams is None or record["stream"] in streams):
                return record
        raise OutputNotLinked("Tool output is not linked to a settled result in this turn")

    def _output_fallback(self, record):
        if record["stream"] not in ("stdout", "stderr") or record["step"] is None:
            return None
        key = self.call_key(record["step"], record["call_id"])
        job_id = (self.effects.get(key, {}).get("proof") or {}).get("foreground_job")
        if job_id is None:
            return None
        from wairu.sessions.foreground_jobs import retained_foreground_output

        return lambda: retained_foreground_output(self, job_id, record)

    def read_output(self, artifact_id: str, offset: int, limit: int, *, streams=None) -> tuple[dict[str, Any], bytes]:
        record = self._output_record(artifact_id, streams=streams)
        data = read_artifact(self.output_directory, record, offset, limit, fallback=self._output_fallback(record))
        return public_output_record(record), data

    def find_output(self, artifact_id: str, offset: int, limit: int, literal: str):
        record = self._output_record(artifact_id)
        match, start, data = find_artifact(
            self.output_directory, record, offset, limit, literal, fallback=self._output_fallback(record),
        )
        return {**public_output_record(record), **output_match_fields(match, record["retained_bytes"])}, start, data

    def participant_sources_before(self, step=None):
        return {digest: packet for number, packets in self.participant_source_steps.items()
                if step is None or number < step for digest, packet in packets.items()}

    def pool_cooldown_status(self) -> dict[str, Any]:
        if not self.pool_cooldowns or not self.pool or self.closed or self.cancelled or self.archive_request:
            return {}
        return cooldown_status(self.pool_cooldowns, len(self.pool.offers))

    def status(self) -> dict[str, Any]:
        from wairu.sessions.darwin_dialogue import dialogue_metadata
        from wairu.sessions.participant_guidance import participant_source_status

        participant_guidance = self.opened.get("participant_guidance", {})
        participant_sources = participant_guidance.get("sources") or self.participant_sources_before()
        recall = self.opened.get("memory_recall")
        recall_status = None
        if self.opened.get("headless_prompt_version") in HEADLESS_RECALL_PROMPT_VERSIONS:
            if self.headless_prompt is not None:
                recall = self.headless_prompt["memory_recall"]
                recall_status = headless_recall_summary(self.headless_prompt)["status"]
            elif not (self.closed or self.cancelled or self.archived):
                recall_status = "pending"
        calls = []
        for step in self.steps.values():
            for call in step["calls"]:
                key = self.call_key(step["step"], call["id"])
                state = "proposed"
                if key in self.results:
                    state = "settled"
                elif key in self.effects:
                    state = "started"
                item = {"id": call["id"], "name": call["name"], "state": state}
                if self.step_scoped:
                    item["step"] = step["step"]
                hooks = [self.tool_hooks[key, phase].copy()
                         for phase in ("pre_tool", "post_tool") if (key, phase) in self.tool_hooks]
                if hooks:
                    item["hooks"] = hooks
                proof = self.effects.get(key, {}).get("proof") or {}
                if swarm := proof.get("swarm"):
                    item["swarm_batch"] = swarm["batch"]
                if private_council := proof.get("private_council"):
                    item["private_council"] = private_council["child"]
                    if approval_at := self.effects[key].get("private_council_approval_at"):
                        item["private_council_approval_at"] = approval_at
                if program := proof.get("program"):
                    item["program_workflow"] = program["workflow"]
                if offer := proof.get("editor_handoff"):
                    item["editor_handoff"] = {"request_id": offer["request_id"],
                                              "state": "settled" if key in self.results else "awaiting_acknowledgment"}
                    if "versioned" in offer:
                        item["editor_handoff"]["mode"] = "versioned"
                saved = self.results.get(key, {})
                if saved and (shell := shell_result_summary(call["name"], saved["result"])):
                    item["shell_outcome"] = shell
                if "shell_completion" in saved:
                    item["shell_completion"] = {
                        "effect_sequence": saved["shell_completion"], "result_sequence": saved["sequence"],
                    }
                if "resource_usage" in saved:
                    item["resource_usage"] = saved["resource_usage"]
                if "mcp_owner_result" in saved:
                    item["mcp_owner_result"] = {**saved["mcp_owner_result"], "result_sequence": self.result_sequences[key]}
                if "shell_owner_result" in saved:
                    item["shell_owner_result"] = {**saved["shell_owner_result"], "result_sequence": self.result_sequences[key],
                                                   "outcome": "observed" if saved["result"]["success"] else "unknown"}
                calls.append(item)
        outputs = [public_output_record(record) for record in self.output_records()]
        instructions = self.opened.get("workspace_instructions")
        scoped = [
            {
                "scope": event["capture"]["scope"], "sources": event["capture"]["sources"],
                "step": event["step"], "call_id": event["call_id"], "sequence": event["sequence"],
            }
            for event in self.instruction_activations.values()
        ]
        no_send = self.provider_no_send_source() if self.provider_retry_eligible else None
        limit_reached = self.tool_round_limit_reached
        return {
            "turn_id": self.id,
            "through_seq": self.tail,
            "closed": self.closed is not None,
            **({"headless_cancellation": True} if self.opened.get("headless_cancellation") else {}),
            **({"cancelled": self.cancelled} if self.cancelled else {}),
            **({"paused": self.paused} if self.paused and not self.cancelled else {}),
            **({"headless_review": True, "pending_approvals": [
                {field: request[field] for field in ("request_id", "sequence", "tool", "step")}
                for request in self.pending_approval_requests()
            ]} if self.opened.get("headless_review") else {}),
            **({"headless_review_only": self.opened["headless_review_only"]} if "headless_review_only" in self.opened else {}),
            **({"headless_tool_scope": self.opened["headless_tool_scope"]} if "headless_tool_scope" in self.opened else {}),
            **({"swarm_readers": readers} if (readers := self.opened.get("swarm_scope", {}).get("review_readers")) else {}),
            **({"swarm_require_reads": True} if self.opened.get("swarm_scope", {}).get("require_reads") else {}),
            **({"swarm_batches": used} if (used := coding_swarm_batch_usage(self)) else {}),
            **({"headless_repair_source": self.opened["headless_repair_source"]}
               if "headless_repair_source" in self.opened else {}),
            **({"required_check": check} if (check := required_check_report(self, pending=self.closed is None)) else {}),
            **({"required_edits": edits} if (edits := required_edits_report(self)) else {}),
            **({"read_edit_recovery": self.read_edit_recovery} if self.read_edit_recovery else {}),
            **({"read_edit_refresh": {"sequence": self.read_edit_refresh["sequence"],
                                      "reservation_sequence": self.read_edit_refresh["reservation_sequence"],
                                      "file_count": len(self.read_edit_refresh["sources"])}}
               if self.read_edit_refresh else {}),
            **({"spec_verification": self.closed["spec_verification"]}
               if self.closed and "spec_verification" in self.closed else {}),
            **self.checkpoint_status_fields(),
            **({"check_finish": self.check_finish} if self.check_finish is not None else {}),
            **({"local_verifier_fallback": {key: self.local_verifier_fallback[key] for key in
                ("step", "model_result_sequence", "sequence")}} if self.local_verifier_fallback else {}),
            **({"output_truncated": True} if self.closed and self.closed.get("output_truncated") else {}),
            **({"truncated_tool_stream": True} if self.truncated_tool_stream else {}),
            **({"headless_route": self.opened["headless_route"]["choice"]} if "headless_route" in self.opened else {}),
            **({"pin_task": True} if self.opened.get("pin_task") is True else {}),
            **({"revisioned_file_reads": True} if self.revisioned_file_reads else {}),
            **({"offload_shell_feedback": True} if self.opened.get("offload_shell_feedback") else {}),
            **({"offload_file_feedback": True} if self.opened.get("offload_file_feedback") else {}),
            **({"max_tool_rounds": self.opened["max_tool_rounds"]} if "max_tool_rounds" in self.opened else {}),
            **({"boundary_argument_repair": {
                "step": repair, "rejection_sequence": self.step_sequences[repair - 1],
            }} if (repair := self.boundary_argument_repair_step) is not None else {}),
            **({"tool_round_limit_reached": limit_reached} if limit_reached is not None else {}),
            **({"tool_schema_budget": self.opened["tool_schema_budget"]} if "tool_schema_budget" in self.opened else {}),
            **({"tool_schema_eager": self.opened["tool_schema_eager"]} if "tool_schema_eager" in self.opened else {}),
            **({"tool_search_exact_names": True} if self.opened.get("tool_search_exact_names") else {}),
            **({"participant_guidance": [
                {key: row[key] for key in ("request_id", "alias", "membership_id", "sha256", "source_evidence_sha256")
                 if key in row}
                for row in self.opened["participant_guidance"]["replies"]
            ]} if "participant_guidance" in self.opened else {}),
            **({"participant_patch_paths": paths} if (paths := participant_guidance.get("patch_paths")) else {}),
            **({"participant_sources": [
                participant_source_status(digest, packet) for digest, packet in participant_sources.items()
            ]} if participant_sources else {}),
            **({"program_capability": {
                "state": "available" if self.program_profile else "unavailable" if self.program_admission else "pending",
                "bindings": self.program_profile["bindings"] if self.program_profile else [],
            }} if self.headless_program else {}),
            "model_steps_settled": len(self.steps),
            "unsettled_model_step": self.inflight,
            **({"response_validation": (
                self.closed["response_validation"] if self.closed is not None else {
                    "schema_sha256": self.response_schema.digest,
                    "status": "pending",
                    **({"repair_step": self.response_repair["step"]} if self.response_repair else {}),
                }
            )} if self.response_schema else {}),
            **({"response_repair_format": "json_schema"}
               if self.response_repair and "response_format" in self.response_repair else {}),
            **({"findings_repair_limit": self.opened["findings_repair_limit"],
                "findings_repair_steps": sorted(self.findings_repairs)}
               if "findings_repair_limit" in self.opened else {}),
            **({
                "budget_id": self.budget_id,
                "settled_spend_attempts": [item["spend"]["attempt"] for item in self.steps.values()],
                **({
                    "pool": self.pool_name,
                    "pending_pool_attempts": (
                        self.pool.attempt_ids(self.provider_attempt["completion"]["key"]) if self.inflight is not None
                        else []
                    ),
                } if self.pool_name else {
                    "pending_spend_attempt": (
                        self.provider_attempt["completion"]["key"] if self.inflight is not None else None
                    ),
                }),
            } if self.budget_id else {}),
            **self.pool_cooldown_status(),
            **({"reconciled_model_steps": list(self.reconciled_attempts.values())} if self.reconciled_attempts else {}),
            **({"provider_retry_eligible": self.provider_retry_eligible and no_send is None and not self.has_stored_response()}
               if self.inflight is not None else {}),
            **({"provider_wait": "capacity"} if no_send == "capacity_queue" else {}),
            **({"provider_admission": "not_recorded"} if no_send == "spend_ledger" else {}),
            **({"provider_retry": {
                **_public_provider_retry(self.last_provider_retry),
                "pending": self.pending_provider_retry is not None,
            }} if self.last_provider_retry else {}),
            "session_hook": self.session_hook,
            "last_recovery_block": self.blocked,
            **({"last_context_preflight": self.last_preflight} if self.last_preflight else {}),
            **({"tool_schema_recovery": self.tool_schema_recovery} if self.tool_schema_recovery else {}),
            **({"history_handoff": self.active_handoff} if self.active_handoff else {}),
            **({"context_pressure": self.context_pressure} if self.context_pressure else {}),
            **({"direct_input_window": True} if self.direct_input_window else {}),
            **({"context_retry_target": self.opened["context_retry_target"]}
               if "context_retry_target" in self.opened else {}),
            **({"last_context_rejection": {
                **{key: value for key, value in self.last_context_rejection.items() if key not in ("request", "rejection")},
                "rejection": {key: value for key, value in self.last_context_rejection["rejection"].items()
                              if key != "image_source_ids"},
            }} if self.last_context_rejection else {}),
            **({"context_retry": {
                **{key: self.context_retry[key] for key in ("step", "sequence", "rejection_sequence")},
                **({"feedback_calls": len(self.context_retry["feedback"])} if "feedback" in self.context_retry else {}),
                **({"target": self.context_retry["target"]} if "target" in self.context_retry else
                   {"projection": "active_history", **context_pressure_fields(self.context_retry["active_handoff"])}
                   if "active_handoff" in self.context_retry else
                   {"estimate": self.context_retry["handoff"]["estimate"]} if "handoff" in self.context_retry else {}),
            }} if self.context_retry else {}),
            **({"context_retry_stop": self.context_retry_stop} if self.context_retry_stop else {}),
            **({"context_retry_budget": {"limit": self.max_context_retries, "used": self.context_retry_count}}
               if self.max_context_retries > 1 else {}),
            **({"workspace_instructions": {key: instructions[key] for key in ("scope", "sources")}}
               if instructions else {}),
            **({"file_instruction_scopes": scoped, "instruction_sequence": self.instruction_sequence}
               if self.tracks_file_instructions else {}),
            **({"headless_prompt_sequence": self.headless_prompt_sequence} if self.headless_prompt_sequence is not None else {}),
            **({"memory_recall": recall} if recall is not None else {}),
            **({"memory_recall_status": recall_status} if recall_status else {}),
            **({"prior_dialogue": dialogue_metadata(dialogue)} if (dialogue := self.opened.get("prior_dialogue")) else {}),
            **({"dialogue_lookup": {key: lookup[key] for key in ("candidates", "limit", "bytes")}}
               if (lookup := self.opened.get("dialogue_lookup")) else {}),
            **({"tool_output": outputs} if outputs else {}),
            "calls": calls,
            **{key: self.opened[key] for key in ("plan_policy", "accepted_plan") if key in self.opened},
            **({"task_policy": self.task_policy} if self.task_policy is not None else {}),
            **({"headless_questions": True, "questions": [
                {**{field: request[field] for field in ("question_id", "sequence", "step", "deadline_ms")},
                 "state": self.question_resolutions.get(key, {}).get(
                     "state", "interrupted" if self.cancelled else "pending",
                 )}
                for key, request in self.questions.items()
            ]} if self.opened.get("headless_questions") else {}),
            **({
                "parent_session": self.opened["parent_session"],
                "archive_pending": self.archive_request is not None and self.archived is None,
                "archived": self.archived,
                **({"background_reply": self.opened["background_reply"]} if "background_reply" in self.opened else {}),
                **({"steering": [
                    {"step": step, "commands": [item["command_id"] for item in messages]}
                    for step, messages in self.steering_steps.items() if messages
                ]} if self.steering_enabled else {}),
                **({"participant_deliveries": [
                    {"step": step, "state": "delivered" if step in self.steps else "admitted",
                     "replies": [item["request_id"] for item in messages],
                     **({"reply_sources": sources} if (sources := {
                         item["request_id"]: item["source_evidence_sha256"]
                         for item in messages if "source_evidence_sha256" in item
                     }) else {})}
                    for step, messages in self.participant_steps.items() if messages
                ]} if self.opened.get("participant_guidance", {}).get("live") else {}),
                **({"questions": [
                    {"question_id": request["question_id"], "sequence": request["sequence"], "step": request["step"],
                     **({"items": [item["id"] for item in request["questions"]]} if "questions" in request else {}),
                     "state": self.question_resolutions.get(key, {}).get(
                         "state", "interrupted" if self.archive_request or self.cancelled else "pending",
                     )}
                    for key, request in self.questions.items()
                ]} if self.interactive_questions else {}),
                "pending_approvals": [
                    {field: request[field] for field in ("request_id", "sequence", "tool", "step")}
                    for request in self.pending_approval_requests()
                ],
            } if self.interactive else {}),
        }


def _public_provider_retry(retry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in retry.items() if key != "replay_pin"}


def public_output_record(record: dict[str, Any]) -> dict[str, Any]:
    """Expose locations and byte counts in status without command output text."""
    return {k: v for k, v in record.items() if k not in {"head", "tail", "source_contract"}}


class OutputNotLinked(ValueError):
    """No settled result in this turn names the requested artifact."""


class RecordedOutputUnavailable(ValueError):
    """The retained file cannot be read under its recorded binding."""


class RecordedOutputReader:
    """A read-only tool bound to one live dispatcher and its turn receipts."""

    def __init__(self, turn: CodingReceipts, allowed: Callable[[], bool]) -> None:
        self.turn = turn
        self.allowed = allowed

    def definition(self) -> ToolDefinition:
        version = self.turn.opened.get("output_reader")
        return self.tool_definition(self.read, handoff=version in _HANDOFF_OUTPUT_READERS,
                                    searchable=version in _SEARCH_OUTPUT_READERS)

    @staticmethod
    def tool_definition(handler: Callable[..., Any], *, handoff=False, searchable=False) -> ToolDefinition:
        description = (
            "Read verified shell output authorized by this turn or its handoff."
            if handoff else "Read verified bytes from a settled shell output artifact in the current turn."
        )
        if searchable:
            scope = "this turn or its handoff" if handoff else "this turn"
            description = f"Read shell output from {scope}. Use find for a literal match."
        return ToolDefinition(
            name=OUTPUT_READER_TOOL,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT, "default": 1024},
                    **({"find": {"type": "string", "minLength": 1, "maxLength": 256}}
                       if searchable else {}),
                },
                "required": ["artifact_id"],
                "additionalProperties": False,
            },
            handler=handler,
            idempotent=True,
        )

    def _output_binding(self, artifact_id):
        try:
            record = self.turn._output_record(artifact_id, streams=("stdout", "stderr"))
        except OutputNotLinked:
            if self.turn.opened.get("output_reader") not in _HANDOFF_OUTPUT_READERS:
                raise
            from wairu.sessions.handoff_recovery import handoff_output_binding

            directory, record = handoff_output_binding(self.turn, artifact_id)
            return directory, record, None
        return self.turn.output_directory, record, self.turn._output_fallback(record)

    def _read_output(self, artifact_id, offset, limit, find):
        directory, record, fallback = self._output_binding(artifact_id)
        if find is None:
            return record, offset, read_artifact(directory, record, offset, limit, fallback=fallback), {}
        match, start, data = find_artifact(directory, record, offset, limit, find, fallback=fallback)
        return record, start, data, output_match_fields(match, record["retained_bytes"])

    async def read(self, artifact_id: str, offset: int = 0, limit: int = 1024, find: str | None = None) -> dict[str, Any]:
        if not self.allowed():
            raise ValueError("Shell output access was withdrawn")
        if type(offset) is not int or type(limit) is not int or not 1 <= limit <= MODEL_RANGE_LIMIT:
            raise ValueError("Invalid tool output page size or offset")
        if find is not None and self.turn.opened.get("output_reader") not in _SEARCH_OUTPUT_READERS:
            raise ValueError("This recorded output reader does not support search")
        try:
            record, start, data, match_fields = await asyncio.to_thread(self._read_output, artifact_id, offset, limit, find)
        except OSError:
            raise RecordedOutputUnavailable("Stored tool output is unavailable") from None
        if not self.allowed():
            raise ValueError("Shell output access was withdrawn")
        try:
            content = data.decode()
            encoding = "utf-8"
        except UnicodeDecodeError:
            content = b64encode(data).decode("ascii")
            encoding = "base64"
        end = start + len(data)
        return {
            "artifact_id": artifact_id, "stream": record["stream"], "start": start, "end": end,
            "encoding": encoding, "data": content,
            "next_offset": end if data and end < record["retained_bytes"] else None,
            "retained_bytes": record["retained_bytes"], "observed_bytes": record["observed_bytes"],
            **({"source_offset": record["source_offset"]} if "source_offset" in record else {}),
            **match_fields,
            **({"gap": record["gap"]} if "gap" in record else {}),
            **({"source_turn": record["source_turn"], "source_sequence": record["source_sequence"]}
               if "source_turn" in record else {}),
        }


def decide_interactive_approval(
    journal, workspace, turn_id, parent, request_id, cursor, approved, *, arguments_sha256=None, source=None,
    shell_grant=None, denial_reason=None, remember_shell_profile=None,
):
    turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
    turn.load()
    if not turn.interactive or turn.opened["parent_session"] != parent:
        raise ValueError("This approval belongs to a different interactive session")
    return _decide_recorded_approval(
        turn, request_id, cursor, approved, arguments_sha256=arguments_sha256, source=source, shell_grant=shell_grant,
        denial_reason=denial_reason, remember_shell_profile=remember_shell_profile,
    )


def _review_turn(journal, workspace, turn_id):
    turn = CodingReceipts(journal, workspace, turn_id)
    turn.load()
    if not turn.opened.get("headless_review"):
        raise ValueError("This recorded headless turn has no external tool review")
    return turn


def _headless_approval_view(turn, request_id):
    """Select one concrete offer and project its ordinary public review."""
    if request_id is None:
        requests = list(turn.pending_approval_requests())
        if len(requests) != 1:
            raise ValueError("Select an approval request from turn watch or turn show")
        [request] = requests
    else:
        request = next((item for item in turn.requests.values() if item["request_id"] == request_id), None)
        if request is None:
            raise ValueError("Unknown approval request in this turn")
    call = turn._reviewed_call(request)
    if call is None:
        raise ValueError("The reviewed proposal is unavailable")
    key = turn.call_key(request["step"], request["call_id"])
    decision = turn.approvals.get(key)
    state = "pending"
    if decision:
        state = "allowed" if decision["approved"] else "denied"
    elif turn.closed or turn.cancelled or key in turn.results:
        state = "unavailable"
    return request, {**request, "through_seq": turn.tail, "workspace": turn.workspace, "state": state,
                     "arguments": call["arguments"],
                     **({"decision_sequence": turn.approval_sequences[key]} if decision else {})}


def read_headless_approval(journal, workspace, turn_id, request_id=None):
    return _headless_approval_view(_review_turn(journal, workspace, turn_id), request_id)[1]


class PreparedHeadlessApproval:
    """One validated headless offer reused for its corresponding decision.

    Preparation replays and fully validates the recorded turn once. The
    object is short-lived, binds the decision to the selected offer, its
    exact arguments, the turn and the workspace, and never runs a tool or
    advances the live model: the decision is only an ``approval.decided``
    receipt guarded by the journal's expected-tail check and the ordinary
    cancellation and budget fences.
    """

    __slots__ = ("_turn", "_request_id")

    def __init__(self, turn, request_id: str) -> None:
        self._turn = turn
        self._request_id = request_id

    def read(self) -> dict[str, Any]:
        # A detached copy: mutating a caller's nested arguments or preview
        # must never reach the retained validated projection.
        return deepcopy(_headless_approval_view(self._turn, self._request_id)[1])

    def _adopt(self, receipt):
        # Fold one newly committed decision into the retained projection so a
        # retry on this object reuses the exact receipt without replaying the
        # journal. Adoption happens at most once.
        turn = self._turn
        key = next(
            key for key, request in turn.requests.items()
            if request["request_id"] == self._request_id
        )
        if key in turn.approvals:
            return
        event = deepcopy({name: value for name, value in receipt.items() if name not in ("turn_id", "sequence")})
        turn.tail = receipt["sequence"]
        turn._apply("approval.decided", event, receipt["sequence"])

    def decide(self, cursor, approved, *, arguments_sha256=None, denial_reason=None):
        turn = self._turn
        if type(cursor) is not int or cursor < 1 or type(approved) is not bool:
            raise ValueError("A tool decision requires a current journal cursor and an allow or deny choice")
        view = _headless_approval_view(turn, self._request_id)[1]
        if view["state"] == "pending" and cursor != view["through_seq"]:
            # The prepared offer is bound to its own snapshot cursor; never
            # accept an arbitrary newer cursor on this object.
            raise JournalConflict("Stale approval cursor")
        try:
            receipt = _decide_recorded_approval(
                turn, self._request_id, cursor, approved,
                arguments_sha256=arguments_sha256, denial_reason=denial_reason,
            )
        except JournalConflict:
            if view["state"] != "pending":
                raise
            # The commit raced. Keep the original cursor and settle on the
            # ordinary path: it returns the exact concurrent receipt or
            # reports its own JournalConflict.
            return decide_headless_approval(
                turn.journal, turn.workspace, turn.id, self._request_id, cursor, approved,
                arguments_sha256=arguments_sha256, denial_reason=denial_reason,
            )
        if view["state"] == "pending":
            self._adopt(receipt)
        # A detached copy: mutating a caller's nested receipt must never reach
        # the stored request or the adopted decision.
        return deepcopy(receipt)


def prepare_headless_approval(journal, workspace, turn_id, request_id=None):
    """Validate the recorded turn once and bind one offer for review and decision."""
    turn = _review_turn(journal, workspace, turn_id)
    request, _ = _headless_approval_view(turn, request_id)
    return PreparedHeadlessApproval(turn, request["request_id"])


def decide_headless_approval(journal, workspace, turn_id, request_id, cursor, approved, *, arguments_sha256=None,
                             denial_reason=None):
    if type(cursor) is not int or cursor < 1 or type(approved) is not bool:
        raise ValueError("A tool decision requires a current journal cursor and an allow or deny choice")
    return _decide_recorded_approval(_review_turn(journal, workspace, turn_id), request_id, cursor, approved,
                                     arguments_sha256=arguments_sha256, denial_reason=denial_reason)


def _decide_recorded_approval(turn, request_id, cursor, approved, *, arguments_sha256=None, source=None, shell_grant=None,
                              denial_reason=None, remember_shell_profile=None):
    journal, workspace, parent = turn.journal, turn.workspace, turn.parent
    match = next(
        ((key, request) for key, request in turn.requests.items() if request["request_id"] == request_id),
        None,
    )
    if not match:
        raise ValueError("Stale approval request")
    key, request = match
    if arguments_sha256 is not None and request["arguments_sha256"] != arguments_sha256:
        raise JournalConflict("The approval differs from the reviewed proposal")
    remembered_command = None
    if remember_shell_profile is not None:
        remembered_command = _reviewed_shell_command(turn, request)
        if (approved is not True or source is not None or shell_grant is not None or denial_reason is not None
                or remembered_command is None):
            raise ValueError("Remembering a command requires an exact local shell approval")
    body = {field: request[field] for field in ("request_id", "step", "call_id", "file")}
    if "files" in request:
        body["files"] = request["files"]
    for binding in ("index_job", "managed_job", "swarm_job", "swarm_message"):
        if binding in request:
            body[binding] = request[binding]
    body.update(approved=approved, reviewed_at=cursor)
    if denial_reason is not None:
        if approved is not False or source is not None or shell_grant is not None:
            raise ValueError("A reason can only accompany an operator denial")
        body.update(source=OPERATOR_DENIAL_SOURCE, denial_reason=normalize_denial_reason(denial_reason))
    elif source == SHELL_GRANT_SOURCE or shell_grant is not None:
        if (source != SHELL_GRANT_SOURCE or approved is not True or cursor != request["sequence"]
                or not _shell_grant_review(turn, request, shell_grant)):
            raise ValueError("Invalid remembered shell approval decision")
        body.update(source=source, shell_grant=shell_grant)
    elif source is not None:
        if (source != WORKSPACE_EDIT_PERMISSION or approved is not True
                or cursor != request["sequence"] or not workspace_edit_review(turn, request)):
            raise ValueError("Invalid workspace edit permission decision")
        body["source"] = source
    if key in turn.approvals:
        if body != turn.approvals[key]:
            raise JournalConflict("The approval already has a different decision")
        committed = turn.approval_sequences[key]
    else:
        if (
            turn.closed
            or turn.cancelled
            or turn.archive_request
            or turn.tail != cursor
            or key in turn.effects
            or key in turn.results
        ):
            raise JournalConflict("Stale approval cursor")
        def before_decision(db):
            from wairu.sessions.turn_cancellation import require_no_cancel

            require_no_cancel(db, workspace, turn.id, "approval.decided")
            if shell_grant is not None:
                require_current_shell_grant(db, workspace, parent, shell_grant)
            if verify_budget is not None:
                verify_budget(db)
            if remembered_command is not None:
                remember_shell_grant(journal, workspace, parent, remembered_command, remember_shell_profile, db=db)

        verify_budget = None
        if approved and turn.budget_id:
            from wairu.sessions.spending import BudgetLedger, coding_charge_options

            ledger = BudgetLedger(journal, workspace)
            receipt = turn.steps[request["step"]]["spend"]

            def verify_budget(db):
                try:
                    ledger.check_settled(
                        db, turn.budget_id, turn.budget_owner, receipt["attempt"], receipt["model"],
                        {name: receipt[name] for name in ("prompt_tokens", "completion_tokens")},
                        **coding_charge_options(turn, receipt),
                    )
                except (OSError, ValueError, sqlite3.Error) as exc:
                    raise UnsettledTurn("budget_unconfirmed", str(exc)) from exc

        committed = journal.append(
            stream=turn.id, workspace=workspace, parent=parent, category=turn.category,
            expected_tail=cursor, command=f"approval.decided/{key}", kind="approval.decided", body=body,
            before_insert=before_decision,
        )
    return {**body, "turn_id": turn.id, "sequence": committed}
