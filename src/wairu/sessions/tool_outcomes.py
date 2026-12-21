"""Shared interpretation of Wairu's tool results."""

import json
import re
from typing import Any

from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED, WORKFLOW_REVIEW_REVISION_NOTICE
from wairu.plugins.patch_files import DIRECTORY_BUSY, PATCH_FILES
from wairu.plugins.text_edits import REVISIONED_TEXT_FEEDBACK, byte_revision
from wairu.plugins.workspace import WORKSPACE_PATH_PREFIX
from wairu.sessions.file_publication import PUBLICATION_LABELS
from wairu.sessions.journal import contract_digest
from wairu.sessions.required_check import ShellTestPolicy, required_check_summary
from wairu.sessions.signals import GOAL_COMPLETE, NEEDS_ESCALATION
from wairu.sessions.source_read_advice import SOURCE_READ_SUGGESTED

RESEARCH_EVIDENCE_FEEDBACK = "research_evidence_v1"


def format_research_evidence(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


LEGACY_REPEATED_TOOL_FAILURE_POLICY = 1
ARTIFACT_TOOL_FAILURE_POLICY = 2
UNCHANGED_READ_TOOL_FAILURE_POLICY = 3
ORDERED_READ_CYCLE_POLICY = 4
ORDER_INDEPENDENT_READ_POLICY = 5
MIXED_TOOL_FAILURE_POLICY = 6
CYCLE_TOOL_FAILURE_POLICY = 7
PYTEST_COLLECTION_FAILURE_POLICY = 8
RETAINED_PYTEST_COLLECTION_FAILURE_POLICY = 9
PYTEST_TARGET_FAILURE_POLICY = 10
REPEATED_TOOL_FAILURE_POLICY = PYTEST_TARGET_FAILURE_POLICY
FAILURE_CYCLE_POLICIES = (
    CYCLE_TOOL_FAILURE_POLICY, PYTEST_COLLECTION_FAILURE_POLICY, RETAINED_PYTEST_COLLECTION_FAILURE_POLICY,
    PYTEST_TARGET_FAILURE_POLICY,
)
MIXED_TOOL_FAILURE_POLICIES = (MIXED_TOOL_FAILURE_POLICY, *FAILURE_CYCLE_POLICIES)
CONTEXTUAL_READ_CYCLE_POLICIES = (ORDER_INDEPENDENT_READ_POLICY, *MIXED_TOOL_FAILURE_POLICIES)
REPEATED_TOOL_FAILURE_POLICIES = (
    LEGACY_REPEATED_TOOL_FAILURE_POLICY, ARTIFACT_TOOL_FAILURE_POLICY, UNCHANGED_READ_TOOL_FAILURE_POLICY,
    ORDERED_READ_CYCLE_POLICY, *CONTEXTUAL_READ_CYCLE_POLICIES,
)
HEADLESS_LOCAL_STALL_POLICY = 1
FINAL_SHELL_OFFLOAD_POLICY = 2
LEGACY_HOST_TOOL_VALIDATION_POLICY = 1
TYPED_HOST_TOOL_VALIDATION_POLICY = 2
# Version 3 allows one correction when the host rejects a flattened proposal.
FLAT_TOOL_REPAIR_POLICY = 3
# Version 4 includes the active exclusive tools in the correction request.
EXCLUSIVE_TOOL_REPAIR_POLICY = 4
# Version 5 records the bounded tool diagnosis and includes it in the correction.
DIAGNOSTIC_HOST_TOOL_VALIDATION_POLICY = 5
# Version 6 can also show the offending fields and their declared limits.
SCHEMA_LIMITS_TOOL_VALIDATION_POLICY = 6
# Version 7 also records required properties and declared JSON types.
SCHEMA_FIELDS_TOOL_VALIDATION_POLICY = 7
# Version 8 bounds repair chains and reopens the allowance after a settled round.
BOUNDED_TOOL_PROPOSAL_REPAIR_POLICY = 8
# Version 9 declares the named item fields of the native single-file editor.
NAMED_EDIT_FIELDS_POLICY = 9
# Version 10 describes native workspace paths and identifies a repeated root prefix.
WORKSPACE_PATH_FIELDS_POLICY = 10
# Version 11 describes the working directory of the native foreground shell.
SHELL_WORKSPACE_PATH_POLICY = 11
# Version 12 adds verified path feedback to settled native shell reads.
SHELL_WORKSPACE_FEEDBACK_POLICY = 12
# Version 13 reports a guarded coding reply's output cutoff separately from redrafting.
GUARDED_OUTPUT_LIMIT_POLICY = 13
# Version 14 gives a recorded worker's verified output cutoff its own terminal outcome.
WORKER_OUTPUT_LIMIT_POLICY = 14
# Version 15 reports conflicting test summaries in settled local shell feedback.
SHELL_TEST_FEEDBACK_POLICY = 15
# Version 16 supplies a native retry argument set for recognized test pipelines.
SHELL_TEST_RETRY_POLICY = 16
# Version 17 publishes retained supervised shell output under its settled result.
FOREGROUND_OUTPUT_ARTIFACT_POLICY = 17
# Version 18 keeps test counts from the terminal stream when its preview changes them.
CAPTURED_TEST_COUNTS_POLICY = 18
# Version 19 binds the dispatched tool definition's policy (permissions, OWASP
# categories, execution target, idempotence, exclusivity, rune binding and the
# stable callable identity) into the recorded runtime tool contract, and
# rechecks it after an approval before any tool effect runs.
TOOL_POLICY_BINDING_POLICY = 19
# Version 20 preserves the first workspace-relative compiler error locations
# from a settled failed native shell result, even when the preview is clipped.
COMPILER_ERROR_LOCATIONS_POLICY = 20
# Version 21 keeps named pytest failures from the same native output capture.
PYTEST_FAILURE_DETAILS_POLICY = 21
# Version 22 binds lossless compact JSON for native multi-range reads to their results.
COMPACT_RANGE_FEEDBACK_POLICY = 22
# Version 23 can restrict the native shell catalog to admitted verification commands.
VERIFIER_ONLY_SHELL_POLICY = 23
# Version 24 can suggest exact declarations when a native symbol lookup misses.
SYMBOL_SUGGESTION_POLICY = 24
# Version 25 distinguishes a native range batch with no readable pages from a successful read.
SOURCE_RANGE_OUTCOME_POLICY = 25
# Version 26 records and reports verified buffered output cutoffs in foreground coding turns.
FOREGROUND_OUTPUT_LIMIT_POLICY = 26
# Version 27 applies a verified cutoff to the structured answer and its repair.
STRUCTURED_OUTPUT_LIMIT_POLICY = 27
# Version 28 can carry a failed draft check past a capped worker reply.
FAILED_DRAFT_CUTOFF_REPAIR_POLICY = 28
# Version 29 routes an omitted batch revision to focused, read-only patch preflight.
FOCUSED_PATCH_REVISION_POLICY = 29
BATCH_PATCH_REVISION_POLICY = 30
# Version 31 recognizes Go and Cargo verdicts alongside existing shell feedback.
EXTENDED_TEST_RUNNERS_POLICY = 31
# Version 32 adds Vitest test, file and unhandled-error counts.
VITEST_SHELL_FEEDBACK_POLICY = 32
# Version 33 keeps Python unittest's terminal outcome in saved shell feedback.
UNITTEST_SHELL_FEEDBACK_POLICY = 33
# Version 34 projects verified workspace search results after approved edits.
WORKSPACE_SEARCH_HISTORY_POLICY = 34
# Version 35 also projects search results superseded within the required native exchange.
STAGED_SEARCH_HISTORY_POLICY = 35
# Version 36 refreshes advisory citations in admitted model handoffs.
SUMMARY_SOURCE_HISTORY_POLICY = 36
# Version 37 pins live working-tree observations when dispatching an admitted model handoff.
LIVE_SUMMARY_SOURCE_HISTORY_POLICY = 37
# Versions 38–42 require explicit replacement text while retaining the selected
# source-history behavior. Earlier recordings keep their original catalogs.
EXPLICIT_EDIT_REPLACEMENT_POLICY = 38
_EXPLICIT_EDIT_BY_SOURCE_POLICY = {
    UNITTEST_SHELL_FEEDBACK_POLICY: EXPLICIT_EDIT_REPLACEMENT_POLICY,
    WORKSPACE_SEARCH_HISTORY_POLICY: 39,
    STAGED_SEARCH_HISTORY_POLICY: 40,
    SUMMARY_SOURCE_HISTORY_POLICY: 41,
    LIVE_SUMMARY_SOURCE_HISTORY_POLICY: 42,
}
# Versions 43–45 bind managed single-file writes to their staged file identity.
_WORKER_FILE_PUBLICATION_POLICY = 43
_WORKER_FOCUSED_PUBLICATION_POLICY = 44
_WORKER_BATCH_PUBLICATION_POLICY = 45
WORKER_FILE_PUBLICATION_BY_POLICY = {
    EXPLICIT_EDIT_REPLACEMENT_POLICY: _WORKER_FILE_PUBLICATION_POLICY,
    FOCUSED_PATCH_REVISION_POLICY: _WORKER_FOCUSED_PUBLICATION_POLICY,
    BATCH_PATCH_REVISION_POLICY: _WORKER_BATCH_PUBLICATION_POLICY,
}
WORKER_FILE_PUBLICATION_POLICIES = tuple(WORKER_FILE_PUBLICATION_BY_POLICY.values())
_SOURCE_POLICY_BY_EXPLICIT_EDIT = {new: previous for previous, new in _EXPLICIT_EDIT_BY_SOURCE_POLICY.items()}
_SOURCE_POLICY_BY_EXPLICIT_EDIT[_WORKER_FILE_PUBLICATION_POLICY] = UNITTEST_SHELL_FEEDBACK_POLICY
EXPLICIT_EDIT_REPLACEMENT_POLICIES = tuple(_SOURCE_POLICY_BY_EXPLICIT_EDIT)
SUMMARY_SOURCE_HISTORY_POLICIES = (SUMMARY_SOURCE_HISTORY_POLICY, LIVE_SUMMARY_SOURCE_HISTORY_POLICY)
HOST_TOOL_VALIDATION_POLICY = EXPLICIT_EDIT_REPLACEMENT_POLICY
BATCH_PATCH_REVISION_POLICIES = (BATCH_PATCH_REVISION_POLICY, _WORKER_BATCH_PUBLICATION_POLICY)
FOCUSED_PATCH_REVISION_POLICIES = (
    FOCUSED_PATCH_REVISION_POLICY, _WORKER_FOCUSED_PUBLICATION_POLICY, *BATCH_PATCH_REVISION_POLICIES,
)
FAILED_DRAFT_CUTOFF_REPAIR_POLICIES = (
    FAILED_DRAFT_CUTOFF_REPAIR_POLICY, *FOCUSED_PATCH_REVISION_POLICIES, EXTENDED_TEST_RUNNERS_POLICY,
    VITEST_SHELL_FEEDBACK_POLICY, UNITTEST_SHELL_FEEDBACK_POLICY, WORKSPACE_SEARCH_HISTORY_POLICY,
    STAGED_SEARCH_HISTORY_POLICY, *SUMMARY_SOURCE_HISTORY_POLICIES, *EXPLICIT_EDIT_REPLACEMENT_POLICIES,
)
STRUCTURED_OUTPUT_LIMIT_POLICIES = (STRUCTURED_OUTPUT_LIMIT_POLICY, *FAILED_DRAFT_CUTOFF_REPAIR_POLICIES)
FOREGROUND_OUTPUT_LIMIT_POLICIES = (FOREGROUND_OUTPUT_LIMIT_POLICY, *STRUCTURED_OUTPUT_LIMIT_POLICIES)
SOURCE_RANGE_OUTCOME_POLICIES = (SOURCE_RANGE_OUTCOME_POLICY, *FOREGROUND_OUTPUT_LIMIT_POLICIES)
SYMBOL_SUGGESTION_POLICIES = (SYMBOL_SUGGESTION_POLICY, *SOURCE_RANGE_OUTCOME_POLICIES)
VERIFIER_ONLY_SHELL_POLICIES = (VERIFIER_ONLY_SHELL_POLICY, *SYMBOL_SUGGESTION_POLICIES)
COMPACT_RANGE_FEEDBACK_POLICIES = (COMPACT_RANGE_FEEDBACK_POLICY, *VERIFIER_ONLY_SHELL_POLICIES)
PYTEST_FAILURE_DETAILS_POLICIES = (PYTEST_FAILURE_DETAILS_POLICY, *COMPACT_RANGE_FEEDBACK_POLICIES)
COMPILER_ERROR_LOCATIONS_POLICIES = (COMPILER_ERROR_LOCATIONS_POLICY, *PYTEST_FAILURE_DETAILS_POLICIES)
TOOL_POLICY_BINDING_POLICIES = (TOOL_POLICY_BINDING_POLICY, *COMPILER_ERROR_LOCATIONS_POLICIES)
CAPTURED_TEST_COUNTS_POLICIES = (CAPTURED_TEST_COUNTS_POLICY, *TOOL_POLICY_BINDING_POLICIES)
FOREGROUND_OUTPUT_ARTIFACT_POLICIES = (FOREGROUND_OUTPUT_ARTIFACT_POLICY, *CAPTURED_TEST_COUNTS_POLICIES)
SHELL_TEST_RETRY_POLICIES = (SHELL_TEST_RETRY_POLICY, *FOREGROUND_OUTPUT_ARTIFACT_POLICIES)
SHELL_TEST_FEEDBACK_POLICIES = (SHELL_TEST_FEEDBACK_POLICY, *SHELL_TEST_RETRY_POLICIES)
WORKER_OUTPUT_LIMIT_POLICIES = (WORKER_OUTPUT_LIMIT_POLICY, *SHELL_TEST_FEEDBACK_POLICIES)
GUARDED_OUTPUT_LIMIT_POLICIES = (GUARDED_OUTPUT_LIMIT_POLICY, *WORKER_OUTPUT_LIMIT_POLICIES)
SHELL_WORKSPACE_FEEDBACK_POLICIES = (SHELL_WORKSPACE_FEEDBACK_POLICY, *GUARDED_OUTPUT_LIMIT_POLICIES)
SHELL_WORKSPACE_PATH_POLICIES = (SHELL_WORKSPACE_PATH_POLICY, *SHELL_WORKSPACE_FEEDBACK_POLICIES)
WORKSPACE_PATH_POLICIES = (WORKSPACE_PATH_FIELDS_POLICY, *SHELL_WORKSPACE_PATH_POLICIES)
NAMED_EDIT_FIELDS_POLICIES = (NAMED_EDIT_FIELDS_POLICY, *WORKSPACE_PATH_POLICIES)
BOUNDED_TOOL_PROPOSAL_REPAIR_POLICIES = (BOUNDED_TOOL_PROPOSAL_REPAIR_POLICY, *NAMED_EDIT_FIELDS_POLICIES)
TOOL_SCHEMA_FIELD_POLICIES = (SCHEMA_FIELDS_TOOL_VALIDATION_POLICY, *BOUNDED_TOOL_PROPOSAL_REPAIR_POLICIES)
TOOL_SCHEMA_POLICIES = (SCHEMA_LIMITS_TOOL_VALIDATION_POLICY, *TOOL_SCHEMA_FIELD_POLICIES)
MAX_TOOL_PROPOSAL_REPAIRS = 3
TOOL_DIAGNOSIS_POLICIES = (DIAGNOSTIC_HOST_TOOL_VALIDATION_POLICY, *TOOL_SCHEMA_POLICIES)
TOOL_SCHEMA_BOUND_RULES = ("minimum", "maximum")
TOOL_SCHEMA_STRING_RULES = ("minLength", "maxLength", "pattern")
BRIEF_ENUM_ARGUMENT_REPAIR = 2
EXCLUSIVE_TOOL_REPAIR_POLICIES = (EXCLUSIVE_TOOL_REPAIR_POLICY, *TOOL_DIAGNOSIS_POLICIES)
FLAT_TOOL_REPAIR_POLICIES = (FLAT_TOOL_REPAIR_POLICY, *EXCLUSIVE_TOOL_REPAIR_POLICIES)
HOST_TOOL_VALIDATION_POLICIES = (LEGACY_HOST_TOOL_VALIDATION_POLICY, TYPED_HOST_TOOL_VALIDATION_POLICY,
                                 *FLAT_TOOL_REPAIR_POLICIES)
DEFAULT_TOOL_ROUNDS = 5
DEFAULT_RECORDED_TOOL_ROUNDS = 8

LEGACY_TOOL_LIMIT_SYNTHESIS_POLICY = 1
TOOL_LIMIT_SYNTHESIS_POLICY = 2
TOOL_LIMIT_SYNTHESIS_POLICIES = (LEGACY_TOOL_LIMIT_SYNTHESIS_POLICY, TOOL_LIMIT_SYNTHESIS_POLICY)
WORKER_TOOL_LIMIT_SYNTHESIS_POLICY = 3
CONTINUABLE_WORKER_SYNTHESIS_POLICY = 4
WORKER_SYNTHESIS_POLICIES = (WORKER_TOOL_LIMIT_SYNTHESIS_POLICY, CONTINUABLE_WORKER_SYNTHESIS_POLICY)
HOST_TOOL_REJECTION = "host_validation"
_TOOL_PROPOSAL_ISSUES = {
    "exclusive_tool": "must run alone in its own tool round",
    "unadvertised_tool": "named a tool outside the advertised catalog",
    "argument_schema": "did not match the tool's argument schema",
    "output_limit": "was in a tool group cut off at the output limit. Send one complete, smaller call",
}
EXIT_TOOL_STALLED = 6
EXIT_TOOL_REJECTED = 7
EXIT_OUTPUT_TRUNCATED = 8
TOOL_STALLED = "repeated_tool_failure"
TOOL_MIXED_STALLED = "repeated_mixed_tool_round"
TOOL_FAILURE_CYCLE_STALLED = "repeated_failure_cycle"
FAILURE_STALL_REASONS = (TOOL_STALLED, TOOL_MIXED_STALLED, TOOL_FAILURE_CYCLE_STALLED)
TOOL_READ_STALLED = "repeated_unchanged_reads"
TOOL_READ_CYCLE_STALLED = "repeated_read_cycle"
TOOL_CYCLE_STALL_REASONS = (TOOL_READ_CYCLE_STALLED, TOOL_FAILURE_CYCLE_STALLED)
TOOL_REJECTED = "invalid_tool_proposal"
TOOL_SYNTHESIS_EMPTY = "empty_tool_synthesis"
TOOL_STALL_MESSAGE = "Tool loop stopped after two identical failed rounds."
TOOL_MIXED_STALL_MESSAGE = "Tool loop stopped after two rounds with the same failures and unchanged local reads."
TOOL_STALL_SYNTHESIS = (
    "The last two tool rounds failed in the same way. Explain the blocker and any verified progress. "
    "Do not call tools or claim that the failed operations succeeded."
)
TOOL_READ_STALL_MESSAGE = "Tool loop stopped after three rounds of unchanged local reads."
TOOL_READ_STALL_SYNTHESIS = (
    "Three consecutive tool rounds returned the same local evidence. Tools are disabled for this answer. "
    "Answer from the saved results. Say what remains unfinished or unverified."
)
TOOL_READ_CYCLE_MESSAGE = "Tool loop stopped after repeating a cycle of unchanged local reads."
TOOL_FAILURE_CYCLE_MESSAGE = "Tool loop stopped after a repeated cycle with no verified progress."
TOOL_STALL_CONTINUATIONS = {
    TOOL_STALLED: TOOL_STALL_SYNTHESIS,
    TOOL_MIXED_STALLED: (
        "Two consecutive rounds returned the same failures and unchanged local reads. Tools are disabled. "
        "Answer from the saved evidence and explain what remains blocked."
    ),
    TOOL_FAILURE_CYCLE_STALLED: (
        "The same sequence of tool rounds failed to make progress twice. Tools are disabled for this answer. "
        "Explain the failed operations, any verified progress, and what would need to change before trying again."
    ),
    TOOL_READ_STALLED: TOOL_READ_STALL_SYNTHESIS,
    TOOL_READ_CYCLE_STALLED: (
        "The same sequence of local reads returned unchanged evidence twice. Tools are disabled for this answer. "
        "Summarize the verified findings and identify what remains unfinished or unverified."
    ),
}
TOOL_STOP_DIAGNOSTICS = (*TOOL_STALL_CONTINUATIONS, TOOL_REJECTED, TOOL_SYNTHESIS_EMPTY)
REPEATABLE_READ_TOOLS = frozenset({"read_file_lines", "read_file_ranges", "glob", "grep", "list_dir"})
TOOL_LIMIT_SYNTHESIS = (
    "This turn reached its tool round limit. Tools are disabled for this answer. "
    "Summarize the settled results and identify any work or verification that remains pending. "
    "Only claim actions and checks confirmed by those results."
)
EMPTY_SYNTHESIS_REDRAFT = (
    "The previous tools-disabled request returned no assistant text. Give a short answer using the settled tool results. "
    "State what remains unfinished or unverified. Do not call tools or repeat an action."
)
WORKER_SYNTHESIS_SIGNAL = (
    f"Give the report as visible text. Finish with {GOAL_COMPLETE} if the assignment is complete. "
    f"If blocked, give the findings so far and finish with {NEEDS_ESCALATION}: <reason>."
)
CONTINUABLE_WORKER_SYNTHESIS_SIGNAL = (
    f"Give the report as visible text. Finish with {GOAL_COMPLETE} if the assignment is complete. "
    "This tool limit applies only to the current iteration. If further tool work can finish the assignment, "
    "state what remains and the next useful action, then end without a completion or escalation signal. "
    f"Use {NEEDS_ESCALATION}: <reason> only for a blocker that another iteration cannot resolve."
)
EMPTY_SYNTHESIS_NOTICE = "The model returned no final text after the tool round limit. Saved tool results are available."
FINDINGS_SYNTHESIS_REDRAFT = (
    "The findings correction returned no complete answer. Output the full findings JSON object directly. "
    "Reuse the source excerpts, check IDs and issue information in the previous correction request. "
    "Retain the verified findings and repair the failed findings."
)
LEGACY_OUTPUT_LIMIT_REDRAFT_POLICY = 1
OUTPUT_LIMIT_REDRAFT_POLICY = 2
REQUIRED_CHECK_TOOL_CUTOFF_RETRY_POLICY = 3
FOREGROUND_TOOL_CUTOFF_RETRY_POLICY = 4
TOOL_CUTOFF_RETRY_POLICIES = (REQUIRED_CHECK_TOOL_CUTOFF_RETRY_POLICY, FOREGROUND_TOOL_CUTOFF_RETRY_POLICY)
OUTPUT_LIMIT_REDRAFT_POLICIES = (
    LEGACY_OUTPUT_LIMIT_REDRAFT_POLICY, OUTPUT_LIMIT_REDRAFT_POLICY, *TOOL_CUTOFF_RETRY_POLICIES,
)
LEGACY_OUTPUT_LIMIT_REDRAFT = (
    "The previous answer was cut off by the model's output limit. "
    "Write a shorter, complete answer using the settled results already in this conversation. "
    "Do not repeat any action. State what remains unfinished or unverified."
)
OUTPUT_LIMIT_REDRAFT = (
    "The previous answer was cut off by the model's output limit. "
    "Write a shorter, complete answer to the original request using the settled results. "
    "Keep the user's requested format and required fields. If the request allows only JSON or another specific format, "
    "return only that format. Express remaining uncertainty within that format where allowed. Do not repeat any action."
)
OUTPUT_LIMIT_NOTICE = "The model reached its output limit. The saved answer is incomplete."
TRUNCATED_TOOL_NOTICE = "The model reached its output limit during a tool proposal. The turn is incomplete."
TRUNCATED_TOOL_RETRY_PROMPT = (
    "The previous native tool proposal hit the output limit. Wairu discarded it and ran none of its tools. "
    "Continue the existing task with one small native tool call for the next necessary action. "
    "For an edit, change only the relevant lines. Use the settled results already in this turn. "
    "Leave earlier completed effects in place."
)
FOCUSED_ANCHOR_READ = "focused_anchor_read"
EDIT_ANCHOR_MISMATCH = "edit_anchor_mismatch"
FOCUSED_REVISION_READ = "focused_revision_read"
FOCUSED_PATCH_REJECTED = "focused_patch_rejected"
TOOL_APPROVAL_PENDING = "approval_pending"
SWARM_BATCH_LIMIT_CODE = "swarm_batch_limit"
TOOL_ERROR_CODES = frozenset({
    "batch_predecessor_failed",
    "invalid_args", "unknown_tool", "denied", "approval_expired", "stale_target", "unavailable", "timeout", "execution_failed",
    "outcome_unknown", *PUBLICATION_LABELS, DIRECTORY_BUSY, SOURCE_READ_SUGGESTED, WORKSPACE_PATH_PREFIX,
    "preview_unavailable", "preview_too_large", FOCUSED_ANCHOR_READ, FOCUSED_REVISION_READ, FOCUSED_PATCH_REJECTED,
    TOOL_APPROVAL_PENDING, SWARM_BATCH_LIMIT_CODE, EDIT_ANCHOR_MISMATCH,
})


def source_history_validation_policy(tool_policy: int | None) -> int | None:
    return _SOURCE_POLICY_BY_EXPLICIT_EDIT.get(tool_policy, tool_policy)


def shell_test_summary_policy(tool_policy: int | None) -> ShellTestPolicy:
    tool_policy = source_history_validation_policy(tool_policy)
    if tool_policy in (UNITTEST_SHELL_FEEDBACK_POLICY, WORKSPACE_SEARCH_HISTORY_POLICY, STAGED_SEARCH_HISTORY_POLICY,
                       *SUMMARY_SOURCE_HISTORY_POLICIES):
        return ShellTestPolicy.UNITTEST
    if tool_policy == VITEST_SHELL_FEEDBACK_POLICY:
        return ShellTestPolicy.VITEST
    if tool_policy == EXTENDED_TEST_RUNNERS_POLICY:
        return ShellTestPolicy.GO_CARGO
    return ShellTestPolicy.STANDARD


def foreground_source_validation(options):
    if options.get("summary_live_limits"):
        return _EXPLICIT_EDIT_BY_SOURCE_POLICY[LIVE_SUMMARY_SOURCE_HISTORY_POLICY]
    if options.get("summary_source_history"):
        return _EXPLICIT_EDIT_BY_SOURCE_POLICY[SUMMARY_SOURCE_HISTORY_POLICY]
    if options.get("staged_search_source_history"):
        return _EXPLICIT_EDIT_BY_SOURCE_POLICY[STAGED_SEARCH_HISTORY_POLICY]
    if options.get("search_source_history"):
        return _EXPLICIT_EDIT_BY_SOURCE_POLICY[WORKSPACE_SEARCH_HISTORY_POLICY]
    return HOST_TOOL_VALIDATION_POLICY


def valid_tool_proposal_issue(issue: object) -> bool:
    if isinstance(issue, dict) and issue.keys() == {"code", "call", "tool", "violations"}:
        try:
            from llmcore.context.tool_feedback import valid_tool_proposal_issue as valid_sdk_issue
        except ImportError:
            return False
        return valid_sdk_issue(issue)
    return (isinstance(issue, dict) and issue.keys() == {"code", "call"}
            and type(issue["code"]) is str and issue["code"] in _TOOL_PROPOSAL_ISSUES
            and type(issue["call"]) is int and 1 <= issue["call"] <= 128)


def foreground_argument_repair_options(section, client=None):
    """Pin the foreground correction contract before opening a Lite turn."""
    section = section if isinstance(section, dict) else {}
    hints = section.get("native_argument_repair_hint", True)
    nested = section.get("native_argument_nested_repair_hint", True)
    single_file = section.get("native_patch_group_repair_hint", True)
    patch_group_scope = section.get("native_patch_group_repair_scope", "full")
    enum = section.get("native_argument_enum_repair_hint", True)
    boundary = section.get("retry_argument_at_boundary", True)
    if any(type(setting) is not bool for setting in (hints, nested, single_file, enum, boundary)):
        raise ValueError("Native argument repair settings must be booleans")
    if patch_group_scope not in ("full", "single-file"):
        raise ValueError("[wairu.protocol].native_patch_group_repair_scope must be full or single-file")
    if client is None:
        from llmcore.api import LLMCore

        client = LLMCore
    if getattr(client, "supports_tool_proposal_string_constraints", False) is not True:
        return {}
    return {"native_argument_repair_hint": hints,
            **({"native_argument_nested_repair_hint": True} if hints and nested else {}),
            **({"native_patch_group_repair_hint": True} if hints and single_file else {}),
            **({"native_patch_group_repair_scope": "single-file"} if hints and patch_group_scope == "single-file" else {}),
            **({"native_argument_enum_repair_hint": BRIEF_ENUM_ARGUMENT_REPAIR} if hints and enum
               and getattr(client, "supports_tool_proposal_enum_constraints", False) is True else {}),
            **({"retry_argument_at_boundary": True} if boundary
               and getattr(client, "supports_tool_proposal_schema_fields", False) is True else {})}


def allow_tool_proposal_repair(policy: int | None, rejections: dict[int, dict], step: int, current: dict) -> bool:
    """Fence repair requests using only prior settled rejections and their safe diagnostics."""
    used = sum(offer["repair"] for number, offer in rejections.items() if number < step)
    if policy not in BOUNDED_TOOL_PROPOSAL_REPAIR_POLICIES:
        return used == 0
    if used >= MAX_TOOL_PROPOSAL_REPAIRS:
        return False
    previous = rejections.get(step - 1)
    if previous is None:
        return True
    if not previous["repair"] or step - 2 in rejections or previous["reason"] != current["reason"]:
        return False
    first, second = previous.get("issue"), current.get("issue")
    if not (valid_tool_proposal_issue(first) and valid_tool_proposal_issue(second)
            and "violations" in first and "violations" in second
            and (first["call"], first["tool"]) == (second["call"], second["tool"])):
        return False

    def fields(issue):
        # Changing the index of an invalid array item repeats the same field.
        return {tuple(part if isinstance(part, str) else None for part in item["path"]) for item in issue["violations"]}

    return fields(first).isdisjoint(fields(second))


def format_tool_proposal_issue(issue: dict, *, include_position: bool = True) -> str:
    if violations := issue.get("violations"):
        details = []
        for row in violations:
            path = "".join(f"[{part}]" if type(part) is int else f".{part}" for part in row["path"])[1:]
            rule = row["rule"]
            if rule in TOOL_SCHEMA_BOUND_RULES:
                limit = "at least" if rule == "minimum" else "at most"
                details.append(f"`{path}` must be {limit} {row['bound']}.")
            elif rule in ("minLength", "maxLength"):
                limit = "at least" if rule == "minLength" else "at most"
                details.append(f"`{path}` must contain {limit} {row['bound']} characters.")
            elif rule == "pattern":
                details.append(f"`{path}` must match the tool's declared string format.")
            elif rule == "enum":
                details.append(f"`{path}` must be one of the values in the advertised tool schema.")
            elif rule == "required":
                details.append(f"`{path}` is required.")
            elif rule == "type":
                details.append(f"`{path}` must have JSON type `{row['expected']}`.")
            else:
                container = f"`{path}`" if path else "the arguments"
                details.append(f"Additional values in {container} must each have JSON type `{row['expected']}`.")
        heading = f"Call {issue['call']} used" if include_position else "Invalid arguments for"
        suffix = " with invalid arguments" if include_position else ""
        return f"{heading} `{issue['tool']}`{suffix}. " + " ".join(details)
    subject = f"Call {issue['call']}" if include_position else "The tool proposal"
    return f"{subject} {_TOOL_PROPOSAL_ISSUES[issue['code']]}."


def format_tool_argument_contract(schema: dict) -> str | None:
    """Describe a small native argument object without copying values or descriptions."""
    fields = _tool_argument_fields(schema)
    if fields is None:
        return None
    return (
        "To retry this tool, build a fresh native call. Use these exact top-level JSON argument names. "
        + fields
        + " Use the matching saved tool results for values and omit other keys."
    )


def _tool_argument_fields(schema):
    properties = schema.get("properties")
    required = schema.get("required", [])
    if (not isinstance(properties, dict) or not 1 <= len(properties) <= 12
            or not isinstance(required, list)
            or any(not isinstance(name, str) or name not in properties for name in required)):
        return None

    groups = {True: [], False: []}
    json_types = ("string", "number", "integer", "boolean", "object", "array", "null")
    for name, field in sorted(properties.items()):
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,47}", name):
            return None
        field_type = field.get("type") if isinstance(field, dict) else None
        label = f"`{name}` ({field_type})" if field_type in json_types else f"`{name}`"
        groups[name in required].append(label)

    return " ".join(
        f"{label} {', '.join(group)}."
        for label, group in (("Required", groups[True]), ("Optional", groups[False])) if group
    )


def _nested_argument_fields(schema, path, depth):
    if not isinstance(schema, dict) or depth > 4:
        return
    if schema.get("type") == "array":
        yield f"`{path}` must be a JSON array using brackets."
        yield from _nested_argument_fields(schema.get("items"), path + "[]", depth + 1)
    elif schema.get("type") == "object" and (fields := _tool_argument_fields(schema)):
        yield f"At `{path}`, supply a JSON object. {fields}"
        for name, field in sorted(schema["properties"].items()):
            yield from _nested_argument_fields(field, f"{path}.{name}", depth + 1)


def format_nested_tool_argument_contract(schema: dict, violations: list[dict]) -> str | None:
    """Describe the declared containers implicated by the rejection."""
    if _tool_argument_fields(schema) is None:
        return None
    names = {row["path"][0] for row in violations if row["path"] and isinstance(row["path"][0], str)}
    parts = []
    remaining = 1000
    for name in sorted(names & schema["properties"].keys()):
        for line in _nested_argument_fields(schema["properties"][name], name, 1):
            remaining -= len(line) + 1
            if remaining < 0:
                return " ".join(parts) or None
            parts.append(line)
    return " ".join(parts) or None


def max_tool_rounds_from_config(section: object, *, recorded: bool = False) -> int:
    default = DEFAULT_RECORDED_TOOL_ROUNDS if recorded else DEFAULT_TOOL_ROUNDS
    rounds = section.get("max_tool_rounds", default) if isinstance(section, dict) else default
    if type(rounds) is not int or rounds < 0:
        raise ValueError("wairu.protocol.max_tool_rounds must be a non-negative integer")
    return rounds


def max_output_tokens_from_config(section: object) -> int | None:
    if not isinstance(section, dict) or "max_output_tokens" not in section:
        return None
    value = section["max_output_tokens"]
    if type(value) is not int or not 0 < value < 2**31:
        raise ValueError("wairu.protocol.max_output_tokens must be a positive 32-bit integer")
    return value


def reasoning_tokens_from_config(section: object, output_limit: int | None) -> int:
    value = section.get("reasoning_tokens", 0) if isinstance(section, dict) else 0
    if type(value) is not int or value < 0:
        raise ValueError("wairu.protocol.reasoning_tokens must be a non-negative integer")
    if value and (output_limit is None or value >= output_limit):
        raise ValueError("wairu.protocol.reasoning_tokens requires a larger max_output_tokens value")
    return value


def output_limit_redraft_from_config(section: object) -> int:
    retry = section.get("retry_truncated_tool_proposal", True) if isinstance(section, dict) else True
    if type(retry) is not bool:
        raise ValueError("wairu.protocol.retry_truncated_tool_proposal must be a boolean")
    return FOREGROUND_TOOL_CUTOFF_RETRY_POLICY if retry else OUTPUT_LIMIT_REDRAFT_POLICY


def offload_shell_feedback_from_config(section: object) -> int | None:
    policy = section.get("offload_shell_feedback", False) if isinstance(section, dict) else False
    if type(policy) is not bool:
        raise ValueError("wairu.protocol.offload_shell_feedback must be a boolean")
    return FINAL_SHELL_OFFLOAD_POLICY if policy else None


def unchanged_file_feedback_count(projection, file_calls):
    """Count repeat confirmations without exporting source paths or feedback."""
    count = 0
    for call_id in file_calls:
        try:
            file_feedback = json.loads(projection[call_id])
        except (ValueError, RecursionError):
            continue
        if (isinstance(file_feedback, dict) and type(receipt := file_feedback.get("unchanged_since_result")) is int
                and receipt > 0):
            count += 1
    return count


def feedback_offload_metadata(body):
    """Report the size and kind of an offload without exposing result text."""
    projection, files = body.get("feedback"), body.get("saved_text_calls", [])
    original, projected = body.get("original_bytes"), body.get("projected_bytes")
    if (not isinstance(projection, dict) or not projection or not isinstance(files, list)
            or any(not isinstance(call, str) or call not in projection for call in files)
            or len(set(files)) != len(files)
            or type(original) is not int or type(projected) is not int or not 0 < projected < original < 2**63
            or any(not isinstance(content, str) for content in projection.values())
            or projected != sum(len(content.encode()) for content in projection.values())):
        return None
    serving = body.get("serving")
    measured = ("pressure_sequence", "before_tokens", "after_tokens", "context_window", "reserved_tokens")
    counts = ({key: serving[key] for key in measured} if isinstance(serving, dict)
              and all(type(serving.get(key)) is int and 0 <= serving[key] < 2**63 for key in measured) else None)
    return {
        "original_bytes": original, "projected_bytes": projected, "projected_results": len(projection),
        "file_results": len(files), "shell_results": len(projection) - len(files),
        **({"unchanged_file_results": count} if (count := unchanged_file_feedback_count(projection, files)) else {}),
        **({"reader": "owner"} if body.get("reader") == "owner" and not files else {}),
        **({"serving": counts} if counts is not None else {}),
    }


def format_feedback_offload(metadata):
    counts = [f"{count:,} {name} {'result' if count == 1 else 'results'}"
              for name in ("file", "shell") if (count := metadata.get(f"{name}_results", 0))]
    if unchanged := metadata.get("unchanged_file_results"):
        counts.append(f"{unchanged:,} unchanged {'reread' if unchanged == 1 else 'rereads'}")
    if serving := metadata.get("serving"):
        counts.append(f"{serving['before_tokens']:,} → {serving['after_tokens']:,} provider-rendered tokens")
    return f"{metadata['original_bytes']:,} → {metadata['projected_bytes']:,} bytes · " + " · ".join(counts)


def tool_limit_notice(limit: int) -> str:
    return f"Tool round limit reached ({limit}). The final request had tools disabled."


def stalled_tool_response(reason: str, text: str, *, expose_text: bool = False) -> str:
    notice = {
        TOOL_MIXED_STALLED: TOOL_MIXED_STALL_MESSAGE,
        TOOL_READ_STALLED: TOOL_READ_STALL_MESSAGE,
        TOOL_READ_CYCLE_STALLED: TOOL_READ_CYCLE_MESSAGE,
        TOOL_FAILURE_CYCLE_STALLED: TOOL_FAILURE_CYCLE_MESSAGE,
    }.get(reason)
    if notice is None:
        notice = TOOL_STALL_MESSAGE
    expose = expose_text or notice not in (TOOL_STALL_MESSAGE, TOOL_MIXED_STALL_MESSAGE)
    return f"{notice}\n\n{text.strip()}" if text.strip() and expose else notice


def recorded_reply_notices(result: dict):
    if type(stop := result.get("local_tool_stop_at")) is int and stop > 0:
        yield f"Closed from tool stop receipt #{stop}."
    if type(limit := result.get("tool_round_limit_reached")) is int and limit > 0:
        yield tool_limit_notice(limit)
    if result.get("truncated_tool_stream"):
        yield TRUNCATED_TOOL_NOTICE
    elif result.get("output_truncated"):
        yield OUTPUT_LIMIT_NOTICE
    if check := result.get("required_check"):
        yield f"Required shell check {required_check_summary(check)}."
    if edits := result.get("required_edits"):
        from wairu.sessions.required_edits import required_edit_notice

        yield required_edit_notice(edits)
    if spec := result.get("spec_verification"):
        from wairu.spec_verification import spec_completion_notices

        yield from spec_completion_notices(spec, show_verdict=not check or check["status"] == "passed")
    if notice := rejected_proposal_notice(result):
        yield notice


def rejected_proposal_notice(result: dict) -> str | None:
    if result.get("tool_stop") != TOOL_REJECTED:
        return None
    checkpoints = result.get("checkpoints") or [result.get("check_checkpoint") or {}]
    if ready := result.get("required_edits_checkpoint"):
        checkpoints = [*checkpoints, ready]
    failures = (
        report for checkpoint in checkpoints if (report := checkpoint.get("result"))
        and report["status"] in ("failed", "inconsistent", "denied", "timed_out", "unconfirmed")
    )
    latest = max(failures, key=lambda report: report["step"], default=None)
    notice = "Tool loop stopped after an invalid native proposal."
    if latest is not None:
        notice += f" Last early verification at step {latest['step']} {required_check_summary(latest)}."
    return notice


def output_limited_answer(step: dict) -> bool:
    finish = step.get("stream_finish_reason") or step.get("buffered_finish_reason")
    return (finish == "length" and not step.get("calls")
            and not step.get("tool_round_rejected") and not step.get("tool_rejection")
            and not step.get("retry_truncated_tool_stream"))


def empty_tool_synthesis(step: dict, limit: int | None, *, recognize_cutoff: bool = False) -> bool:
    return (limit is not None and step["step"] >= limit and isinstance(text := step.get("text"), str)
            and not text.strip() and not step.get("calls") and not step.get("tool_round_rejected")
            and not step.get("tool_rejection") and not (recognize_cutoff and output_limited_answer(step)))


def worker_synthesis_signal(policy: int | None) -> str | None:
    if policy == CONTINUABLE_WORKER_SYNTHESIS_POLICY:
        return CONTINUABLE_WORKER_SYNTHESIS_SIGNAL
    if policy == WORKER_TOOL_LIMIT_SYNTHESIS_POLICY:
        return WORKER_SYNTHESIS_SIGNAL
    return None


def final_redraft_prompt(step: dict, *, output_redraft_policy: int | None, empty_limit: int | None,
                         worker_signal: str | None = None, recognize_cutoff: bool = False,
                         findings: bool = False) -> str | None:
    if findings and (output_limited_answer(step) or empty_tool_synthesis(step, empty_limit)):
        return FINDINGS_SYNTHESIS_REDRAFT
    if output_limited_answer(step):
        if output_redraft_policy in (OUTPUT_LIMIT_REDRAFT_POLICY, *TOOL_CUTOFF_RETRY_POLICIES):
            return OUTPUT_LIMIT_REDRAFT
        if output_redraft_policy == LEGACY_OUTPUT_LIMIT_REDRAFT_POLICY:
            return LEGACY_OUTPUT_LIMIT_REDRAFT
    if empty_tool_synthesis(step, empty_limit, recognize_cutoff=recognize_cutoff):
        return f"{EMPTY_SYNTHESIS_REDRAFT} {worker_signal}" if worker_signal else EMPTY_SYNTHESIS_REDRAFT
    return None


def tool_failure(code: str, message: str) -> dict:
    return {"success": False, "result": None, "error": message, "error_code": code}


OPERATOR_DENIAL_SOURCE = "operator_denial"
PARTICIPANT_VETO_SOURCE = "participant_veto"


def normalize_denial_reason(value: object) -> str:
    if isinstance(value, str):
        reason = value.strip(" ")
        if reason and reason.isprintable() and len(reason.encode("utf-8")) <= 512:
            return reason
    raise ValueError("Use one printable line of up to 512 UTF-8 bytes for the denial reason")


def tool_error_summary(result: dict) -> dict[str, str]:
    """Expose only the classified code, without including private error text."""
    code = result.get("error_code")
    if result.get("success") is False and isinstance(code, str) and code in TOOL_ERROR_CODES:
        return {"error_code": code}
    payload = result.get("result")
    if (
        "error_code" not in result and result.get("success") is True
        and isinstance(payload, dict)
    ):
        code, name = payload.get("error_code"), result.get("tool_name")
        if code == WORKSPACE_PATH_PREFIX and name == "run_command" and payload.get("workspace_path_hints"):
            return {"error_code": WORKSPACE_PATH_PREFIX}
        if not isinstance(payload.get("error"), str) or not payload["error"]:
            return {}
        if code in (DIRECTORY_BUSY, "stale_target") and name in ("write_file", "patch_file", "edit_file", PATCH_FILES):
            return {"error_code": code}
        if code == "stale_target" and name == "agent_swarm" and payload.get("ok") is False:
            return {"error_code": code}
        if code == WORKSPACE_PATH_PREFIX and name in ("list_dir", "grep", "glob", "read_file", "read_file_lines"):
            return {"error_code": WORKSPACE_PATH_PREFIX}
        if code == "invalid_args" and name == "read_saved_text":
            return {"error_code": code}
        if (code == WORKFLOW_REVIEW_REVISION_CHANGED and name == "read_file_lines"
                and payload["error"] == WORKFLOW_REVIEW_REVISION_NOTICE):
            return {"error_code": code}
    return {}


def search_excerpt_is_deferable(match):
    if not isinstance(match, dict):
        return False
    revision = match.get("file_revision")
    next_read = match.get("next_read")
    return (
        match.get("status") == "current" and match.get("source_kind") == "working_tree"
        and isinstance(match.get("content"), str) and bool(match["content"])
        and isinstance(revision, str) and revision.startswith("sha256:")
        and isinstance(next_read, dict) and next_read.get("expected_revision") == revision
    )


def compact_search_feedback(saved: dict, *, archived_refs=None) -> str | None:
    """Keep verified search citations while deferring their text to revision-checked reads."""
    if saved.get("workspace_search") is not True or saved.get("tool_name") != "search_code":
        return None
    report = saved.get("result")
    if not isinstance(report, dict) or report.get("status") != "success":
        return None
    matches = report.get("results")
    if not isinstance(matches, list):
        return None
    projected = []
    omitted = 0
    for rank, match in enumerate(matches, 1):
        if not search_excerpt_is_deferable(match):
            projected.append(match)
            continue
        row = {key: value for key, value in match.items() if key != "content"}
        if ref := (archived_refs or {}).get(rank):
            # next_read.expected_revision already identifies the same file revision.
            row.pop("file_revision")
            row["saved_text"] = ref
        projected.append(row)
        omitted += 1
    if not omitted:
        return None
    hint = "Use read_file_lines with a match's next_read arguments to see its text."
    if archived_refs:
        hint = "Use read_saved_text for a saved_text excerpt and read_file_lines for a revision-pinned next_read."
    return json.dumps({
        **report, "results": projected, "omitted_excerpts": omitted,
        "hint": hint,
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _complete_shell_artifacts(artifacts):
    if not isinstance(artifacts, dict) or not artifacts.keys() <= {"stdout", "stderr"}:
        return None
    streams = {}
    for name, record in artifacts.items():
        if not isinstance(record, dict) or "gap" in record:
            return None
        size, observed = record.get("retained_bytes"), record.get("observed_bytes")
        digest, identifier = record.get("sha256"), record.get("artifact_id")
        if (type(size) is not int or type(observed) is not int or size < 1 or size != observed
                or not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier)
                or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            return None
        streams[name] = {"bytes": size, "sha256": digest}
    return streams


def failed_tool_round(
    calls: list[dict], results: list[dict], *, policy: int = REPEATED_TOOL_FAILURE_POLICY,
) -> str | None:
    """Identify an ordered all-failed round independently of its provider call IDs."""
    if not calls or len(calls) != len(results):
        return None
    entries = []
    for call, result in zip(calls, results, strict=True):
        name = call["name"]
        arguments = call["arguments"]
        if result.get("call_id") != call["id"] or tool_effect_ok(name, result) or result.get("mcp_output"):
            return None
        payload = result.get("result")
        streams = None
        if artifacts := result.get("output_artifacts"):
            if (policy < ARTIFACT_TOOL_FAILURE_POLICY or not shell_exit_details(name, result)
                    or (streams := _complete_shell_artifacts(artifacts)) is None):
                return None
        if name == "run_command" and isinstance(payload, dict):
            ignored = {"job_id", "duration_ms"} | set(streams or ())
            payload = {key: value for key, value in payload.items() if key not in ignored}
            if (policy >= PYTEST_COLLECTION_FAILURE_POLICY
                    and shell_exit_details(name, result) == {"exit_code": 2, "timed_out": False}):
                from wairu.sessions.pytest_output import (
                    PYTEST_COLLECTION_FINGERPRINTS,
                    stable_pytest_collection_output,
                    valid_pytest_output_fingerprints,
                )

                if policy >= RETAINED_PYTEST_COLLECTION_FAILURE_POLICY and streams:
                    fingerprints = payload.pop(PYTEST_COLLECTION_FINGERPRINTS, None)
                    if valid_pytest_output_fingerprints(fingerprints, artifacts):
                        streams.update({stream: {"sha256": item["sha256"], "bytes": item["bytes"]}
                                        for stream, item in fingerprints.items()})
                for stream in ("stdout", "stderr"):
                    if isinstance(output := payload.get(stream), str):
                        if stable := stable_pytest_collection_output(output):
                            payload[stream] = stable
            if policy >= PYTEST_TARGET_FAILURE_POLICY and "pytest_target_failure" in payload:
                from wairu.sessions.pytest_output import (
                    PYTEST_TARGET_FAILURE, stable_pytest_no_tests_output, valid_pytest_target_failure,
                )

                target_failure = payload[PYTEST_TARGET_FAILURE]
                if (shell_exit_details(name, result) == {"exit_code": 4, "timed_out": False}
                        and valid_pytest_target_failure(target_failure, artifacts)):
                    # The preview length does not change the command or its retained output.
                    arguments = {key: value for key, value in arguments.items() if key != "output_tail_lines"}
                    payload[PYTEST_TARGET_FAILURE] = {"target": target_failure["target"]}
                    if fingerprint := target_failure.get("stdout_fingerprint"):
                        streams["stdout"] = {key: fingerprint[key] for key in ("sha256", "bytes")}
                    elif isinstance(output := payload.get("stdout"), str) and (stable := stable_pytest_no_tests_output(output)):
                        payload["stdout"] = stable
        entry = {"name": name, "arguments": arguments, "error": result.get("error"), "result": payload}
        if streams:
            entry["shell_output"] = streams
        entries.append(entry)
    return contract_digest({"failures": entries})


def mixed_failed_tool_round(calls, results, local_reads, *, policy=REPEATED_TOOL_FAILURE_POLICY) -> str | None:
    """Fingerprints failures and unchanged, execution-verified local reads together."""
    if len(calls) != len(results) or len(calls) != len(local_reads):
        return None
    read_calls, read_results, positions = [], [], []
    failed_calls, failed_results = [], []
    for index, (call, result, verified) in enumerate(zip(calls, results, local_reads, strict=True)):
        if result.get("call_id") != call["id"]:
            return None
        if tool_effect_ok(call["name"], result):
            if not verified or result.get("mcp_output") or result.get("output_artifacts"):
                return None
            read_calls.append(call)
            read_results.append(result)
            positions.append(index)
        else:
            failed_calls.append(call)
            failed_results.append(result)
    if not (read_calls and failed_calls):
        return None
    reads = local_read_round(read_calls, read_results)
    failures = failed_tool_round(failed_calls, failed_results, policy=policy)
    if reads and failures:
        return contract_digest({
            "read_positions": positions, "reads": reads, "failures": failures,
            "failure_codes": [tool_error_summary(result) for result in failed_results],
        })
    return None


def local_read_round(calls, results, *, order_independent=False) -> str | None:
    """Fingerprint a group whose handlers have already been verified as local readers."""
    if not calls or len(calls) != len(results):
        return None
    entries = []
    for call, result in zip(calls, results, strict=True):
        name = call["name"]
        if name not in REPEATABLE_READ_TOOLS or not tool_outcome_ok(name, result):
            return None
        entries.append({"name": name, "arguments": call["arguments"], "result": result["result"]})
    if order_independent:
        entries.sort(key=contract_digest)
    return contract_digest({"reads": entries})


def valid_local_text_result(payload) -> bool:
    """Recognize the built-in text reader's successful payload."""
    if (not isinstance(payload, dict) or not isinstance(payload.get("content"), str)
            or type(payload.get("size")) is not int or payload["size"] < 0):
        return False
    if payload.keys() == {"content", "size"}:
        return True
    if (payload.keys() != {"content", "size", "feedback_format", "revision", "revision_status"}
            or payload["feedback_format"] != REVISIONED_TEXT_FEEDBACK):
        return False
    if payload["revision_status"] != "complete":
        return payload["revision"] is None and payload["revision_status"] in ("truncated", "not_editable", "unavailable")
    try:
        data = payload["content"].encode("utf-8")
    except UnicodeEncodeError:
        return False
    return b"\0" not in data and len(data) == payload["size"] and byte_revision(data) == payload["revision"]


def repeated_local_reads(step: int, rounds: list[str]) -> dict | None:
    """Compare consecutive reads made with the same route and instructions."""
    if len(rounds) >= 3 and rounds[-1] == rounds[-2] == rounds[-3]:
        return {"step": step, "sha256": rounds[-1], "reason": TOOL_READ_STALLED}
    for length in (2, 3):
        if len(rounds) < length * 2:
            continue
        pattern = rounds[-length:]
        if len(set(pattern)) > 1 and pattern == rounds[-2 * length:-length]:
            return {"step": step, "sha256": contract_digest({"read_cycle": pattern}),
                    "reason": TOOL_READ_CYCLE_STALLED, "cycle_length": length}
    return None


def cycle_round(calls, results, *, read, failure, mixed) -> tuple[str, str] | None:
    """Keep only unchanged-read candidates and settled, comparable failures."""
    if read:
        return "read", read
    if not (digest := failure or mixed):
        return None
    codes = []
    for call, result in zip(calls, results, strict=True):
        name, payload = call["name"], result.get("result")
        if tool_effect_ok(name, result):
            continue  # A comparable mixed round already verified its successful reads.
        if result.get("error_code") == "outcome_unknown" or name in {"task", "agent_swarm", "batch_task"}:
            return None
        if isinstance(payload, dict) and (
            payload.get("status") in ("unconfirmed", "cancelled", "pending")
            or (name == "edit_file" and payload.get("applied"))
            or (name == PATCH_FILES and (files := payload.get("files")) is not None and (
                not isinstance(files, list) or any(not isinstance(row, dict) or row.get("state") != "before" for row in files)
            ))
        ):
            return None
        codes.append(tool_error_summary(result))
    return "failure", contract_digest({"round": digest, "codes": codes})


def repeated_failure_cycle(step: int, rounds: list[tuple[str, str]]) -> dict | None:
    """Require two identical passes through distinct rounds, including a failure."""
    for length in (2, 3):
        pattern = rounds[-length:]
        if (len(rounds) >= 2 * length and pattern == rounds[-2 * length:-length]
                and len(set(pattern)) > 1 and any(kind == "failure" for kind, _ in pattern)):
            return {"step": step, "sha256": contract_digest({"failure_cycle": pattern}),
                    "reason": TOOL_FAILURE_CYCLE_STALLED, "cycle_length": length}
    return None


def shell_detached(tool_name: str, execution: dict) -> bool:
    payload = execution.get("result")
    return (
        tool_name == "run_command" and execution.get("success") is True and isinstance(payload, dict)
        and payload.get("status") == "detached" and "returncode" in payload and payload["returncode"] is None
        and isinstance(payload.get("job_id"), str)
    )


def shell_result_summary(tool_name: str, execution: dict) -> dict:
    """Project shell outcomes and bounded evidence without exposing raw output."""
    payload = execution.get("result")
    if tool_name != "run_command" or execution.get("success") is not True or not isinstance(payload, dict):
        return {}
    if shell_detached(tool_name, execution):
        return {"state": "detached", "job_id": payload["job_id"],
                **({"detach_reason": reason} if (reason := payload.get("detach_reason")) else {})}
    state = _shell_state(payload)
    summary = shell_exit_details(tool_name, execution)
    if state in ("blocked", "unconfirmed", "cancelled", "failed"):
        summary["state"] = state
    if isinstance(job := payload.get("job_id"), str) and job:
        summary["job_id"] = job
    if sites := payload.get("python_failure_sites"):
        from wairu.sessions.python_failure_sites import valid_python_failure_sites

        if valid_python_failure_sites(sites):
            summary["python_failure_sites"] = sites
    if regression := payload.get("repair_regression"):
        summary["repair_regression"] = regression
    if isinstance(cases := payload.get("pytest_failed_cases"), list) and cases:
        from wairu.sessions.pytest_output import valid_pytest_failed_cases

        if valid_pytest_failed_cases(cases, len(cases)):
            summary["pytest_failed_cases"] = cases
    outputs = execution.get("output_artifacts")
    if isinstance(outputs, dict):
        fields = ("artifact_id", "observed_bytes", "retained_bytes", "gap")
        refs = {name: {key: record[key] for key in fields if key in record}
                for name in ("stdout", "stderr") if isinstance(record := outputs.get(name), dict)}
        if refs:
            summary["output_artifacts"] = refs
    return summary


def _shell_state(payload: dict) -> str | None:
    if (status := payload.get("status")) is not None:
        return status
    # Older blocked results carried the policy denial only in the shell payload.
    if (payload.get("returncode") == -1 and payload.get("stdout") == ""
            and isinstance(stderr := payload.get("stderr"), str) and stderr.startswith("Blocked command pattern:")):
        return "blocked"
    return None


def shell_exit_details(tool_name: str, execution: dict) -> dict:
    payload = execution.get("result")
    if (tool_name == "run_command" and execution.get("success") is True and isinstance(payload, dict)
            and type(payload.get("returncode")) is int
            and _shell_state(payload) not in ("blocked", "unconfirmed", "cancelled", "failed")):
        return {"exit_code": payload["returncode"], "timed_out": payload.get("timed_out") is True}
    return {}


def successful_shell_feedback(result):
    details = shell_exit_details(result.get("tool_name"), result)
    return details == {"exit_code": 0, "timed_out": False} and not any(
        result["result"].get(field) for field in ("test_summary_conflicts", "test_pipeline_runner")
    )


def shell_activity_details(tool_name: str, execution: dict) -> dict:
    details = shell_exit_details(tool_name, execution)
    if details:
        for field in ("test_summary_conflicts", "test_pipeline_runner"):
            if value := execution["result"].get(field):
                details[field] = value
    return details


def shell_exit_label(details: dict) -> str:
    label = f"exit {details['exit_code']}"
    if details.get("test_summary_conflicts"):
        label += " · test output conflicts"
    elif details.get("test_pipeline_runner"):
        label += " · test runner exit unconfirmed"
    return f"timed out ({label})" if details.get("timed_out") is True else label


class ObservedToolArguments(dict):
    """Keep the callback's argument mapping and carry trusted dispatch observations."""

    def __init__(self, arguments: dict, elapsed_ns: int, result: Any, *, error_code: str | None = None):
        super().__init__(arguments)
        self.elapsed_ns = elapsed_ns
        self.error_code = error_code
        self.result_sequence: int | None = None
        self.turn_id: str | None = None
        self.counts = {
            field: len(result[field]) for field in ("lines", "entries", "matches")
            if isinstance(result, dict) and isinstance(result.get(field), list)
        }


def source_range_summary(tool_name: str, execution: dict[str, Any]) -> dict:
    """Count readable pages in a host-classified native batch result."""
    if tool_name != "read_file_ranges" or execution.get("classify_source_ranges") is not True:
        return {}
    payload = execution.get("result")
    pages = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(pages, list) or not 1 <= len(pages) <= 4 or not all(isinstance(page, dict) for page in pages):
        return {}
    failed = sum("error" in page for page in pages)
    return {"source_ranges": {"succeeded": len(pages) - failed, "failed": failed}}


def format_source_range_summary(counts: dict) -> str:
    succeeded, failed = counts.get("succeeded", 0), counts.get("failed", 0)
    return f"{succeeded:,}/{succeeded + failed:,} source ranges read"


def tool_outcome_ok(tool_name: str, execution: dict[str, Any]) -> bool:
    """Interpret a completed invocation using Wairu's built-in tool result contracts."""
    if not execution.get("success"):
        return False
    payload = execution.get("result")
    if not isinstance(payload, dict):
        return True
    if payload.get("error") or payload.get("status") == "error":
        return False
    if ranges := source_range_summary(tool_name, execution):
        return ranges["source_ranges"]["succeeded"] > 0
    if tool_name in {"task", "agent_swarm"} and "ok" in payload:
        return payload["ok"] is True
    if tool_name == "batch_task" and isinstance(payload.get("results"), list):
        return all(isinstance(member, dict) and member.get("ok") is True for member in payload["results"])
    if tool_name == "run_command":
        return (_shell_state(payload) not in {"blocked", "unconfirmed", "cancelled", "failed", "detached"}
                and payload.get("returncode", 0) == 0 and not payload.get("timed_out", False)
                and not payload.get("unconfirmed_edit_inputs"))
    if tool_name == "edit_file":
        return payload.get("failed", 0) == 0
    return True


def tool_effect_ok(tool_name: str, execution: dict) -> bool:
    """A completed detach confirms the handoff, while the command's exit remains pending."""
    return shell_detached(tool_name, execution) or tool_outcome_ok(tool_name, execution)


def recorded_tool_result_state(tool: str, result: dict, *, executed: bool, denied: bool = False) -> str:
    """Classify a settled tool receipt independently of handler return status."""
    error = tool_error_summary(result).get("error_code")
    if not executed:
        return "denied" if denied or error == "denied" else "skipped"
    if error == "outcome_unknown":
        return "outcome unconfirmed"
    if error in PUBLICATION_LABELS:
        return PUBLICATION_LABELS[error]
    if shell_detached(tool, result):
        return "detached"
    return "succeeded" if tool_outcome_ok(tool, result) else "failed"


def tool_outcome_status(outcome: dict) -> str:
    if (state := outcome.get("state")) in ("detached", "unconfirmed"):
        return state
    if outcome.get("error_code") in ("invalid_args", "stale_target"):
        return "error"
    if not outcome["approved"]:
        return "denied"
    return "success" if outcome["ok"] else "error"
