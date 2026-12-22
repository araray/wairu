"""Project hosted Darwin phases onto the recorded worker's effect broker."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sqlite3
from contextlib import ExitStack, aclosing, nullcontext
from dataclasses import asdict
from functools import partial
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.line_reader import (
    WORKFLOW_REVIEW_REVISION_CHANGED,
    WORKFLOW_REVIEW_REVISION_NOTICE,
    numbered_page_handoff,
)
from wairu.plugins.patch_files import MAX_FILES, PATCH_FILES
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.context_retry_evidence import record_context_rejection
from wairu.sessions.darwin_source_history import GREP_SOURCE_POLICY
from wairu.sessions.journal import _is_contention, contract_bytes, contract_digest
from wairu.sessions.live_native_sources import require_current_worktree_sample
from wairu.sessions.signals import worker_escalation
from wairu.sessions.spending import format_usd, valid_managed_charge_fields
from wairu.sessions.summary_live_sources import live_limits, valid_live_limits
from wairu.sessions.swarm_retry import WORKER_BUDGET_WAIT, WORKER_RETRY_SOURCE_CHANGED
from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch
from wairu.sessions.swarm_darwin_live_sources import (
    ARCHIVED_GREP_SOURCE_POLICY,
    ARCHIVE_SOURCE_REFRESH,
    LIVE_SOURCE_LIMITS,
    LIVE_SOURCE_OWNED_FIRST,
    LIVE_SOURCE_RECEIPT,
    OPENING_SOURCE_REVISIONS,
    VERIFY_RETRY_SOURCES,
    WorktreeHistorySources,
    valid_live_source_receipt,
)
from wairu.sessions.swarm_edit_evidence import post_edit_evidence, render_edit_evidence
from wairu.sessions.swarm_inbox import QueuedInstructionWithdrawn
from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY
from wairu.sessions.swarm_scheduling import worker_dispatch_refusal
from wairu.sessions.swarm_read_redirect import (
    DIRECTIVE,
    NUMBERED_MATCHING,
    edit_correction_page,
    edit_correction_windows,
    find_mixed_read_reuse,
    find_read_redirect,
    read_redirect_rejection,
    redirect_pages,
    reused_numbered_pages,
    reused_pages_current,
    restore_edit_correction_windows,
    unapplied_anchor_rejection,
)
from wairu.sessions.swarm_revision_context import render_revision_context, revision_context
from wairu.sessions.swarm_required_paths import pending_reserved_edit_paths
from wairu.sessions.swarm_routes import pinned_route
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_TOOLS, required_edit_members
from wairu.sessions.tool_outcomes import (
    TOOL_REJECTED, format_tool_argument_contract, format_tool_proposal_issue, output_limited_answer, tool_error_summary,
    tool_outcome_ok, valid_tool_proposal_issue,
)
from wairu.sessions.turn_steering import SteeringAdvanced
from wairu.sessions.turn_usage import valid_model_usage
from wairu.sessions.usage import (
    UsageRoute,
    WorkerSpendStopped,
    estimate_route_cost,
    nonnegative_usd,
)
from wairu.sessions.worktrees import WorkerCheckoutChanged

_PROTOCOL = "llmcore.hosted-darwin-tools.v2"
_BATCH_PROTOCOL = "llmcore.hosted-darwin-tools.v3"
_REPAIR_PROTOCOL = "llmcore.hosted-darwin-tools.v4"
_PHASES = frozenset({"cognitive.plan", "cognitive.think", "cognitive.reflect", "cognitive.finalize"})
_LIMIT_FINALIZATIONS = frozenset({"forced_finalize", "synthesis_fallback", "tool_attempt_limit"})
_CONTEXT_COUNTS = frozenset({
    "system_bytes", "user_bytes", "prior_message_bytes", "prior_messages", "tool_schema_bytes", "tool_count",
})
_HISTORY_LIMITS = frozenset({
    "iterations", "excerpt_chars", "finalize_iterations", "finalize_excerpt_chars", "retry_excerpt_chars",
})
RETRY_OMIT_CONFIRMED_READS = "retry_omit_confirmed_reads"
_RETRY_READ_FEEDBACK = "retry_read_feedback"
_DESCRIPTOR_OPTIONS = (
    "reflection_mode", "reflect_initial_context", "require_final_answer", "compact_context", "history_limits",
    "max_proposal_repairs",
    "compact_observation_actions", "finalize_on_tool_limit", "allow_host_handoff",
    "retry_history_iterations", "retry_excerpt_keep_tail",
    "project_history_results", "project_history_context", "prepare_history_results",
)
_LIMITS = ("max_iterations", "max_model_attempts", "max_tool_attempts")
_ENGINE_ARGS = ("descriptor", "planning_mode", *_LIMITS)
_REVIEW_BINDING_FIELDS = set(_ENGINE_ARGS) | {
    "workflow_reader", "show_spend_availability", "max_phase_input_tokens", "tool_budget_guidance",
    RETRY_OMIT_CONFIRMED_READS,
}
_TOOLS = WORKTREE_TOOLS | {PATCH_FILES}
_WRITE_TOOLS = WORKTREE_EDITS | {PATCH_FILES}
_EDIT_EVIDENCE_SPELL = "wairu/subagents/post_edit_evidence"
_REVISION_CONTEXT_SPELL = "wairu/subagents/revision_context"
_READ_REDIRECT_SPELL = "wairu/subagents/read_redirect"
_TOOL_BUDGET_SPELL = "wairu/subagents/tool_budget"
_EDIT_CORRECTION_SPELL = "wairu/subagents/edit_correction_evidence"
_TURN_HISTORY_SPELL = "wairu/subagents/darwin_turn_history"
DRAFT_CHECK_FEEDBACK = "native_v1"
_RESERVED_EDIT_REJECTION = "required_edit_pending"
_IDENTICAL_EDIT = "The replacement text is identical to the original. Use a native edit that changes the assigned file."
_MISSING_EDIT = "The required edit is still pending. Make the edit now, or use NEEDS_ESCALATION if it cannot be made safely."


def _valid_guidance(guidance):
    return (
        isinstance(guidance, dict)
        and set(guidance) == {"spell", "layer", "source_revision", "text"}
        and all(isinstance(guidance[key], str) and guidance[key].strip() for key in ("spell", "text"))
        and all(guidance[key] is None or isinstance(guidance[key], str) for key in ("layer", "source_revision"))
    )


def _valid_edit_evidence(policy):
    return (
        isinstance(policy, dict) and set(policy) == {"max_paths", "guidance"}
        and type(policy["max_paths"]) is int and policy["max_paths"] > 0
        and _valid_guidance(policy["guidance"])
    )


def _valid_history_limits(limits):
    return (
        isinstance(limits, dict) and limits.keys() <= _HISTORY_LIMITS
        and all(type(value) is int and value > 0 for value in limits.values())
    )


def _valid_revision_context(policy):
    return (
        isinstance(policy, dict)
        and policy.keys() - {"guidance", "repeated_read_excerpt_chars"} == {"max_paths", "max_ranges"}
        and all(type(policy[key]) is int and policy[key] > 0 for key in policy if key != "guidance")
        and ("guidance" not in policy or _valid_guidance(policy["guidance"]))
    )


def _valid_edit_correction_evidence(policy):
    return (
        isinstance(policy, dict)
        and policy.keys() - {"max_paths", "keep_unapplied", "anchor_windows"} == {"excerpt_chars", "probe_bytes", "guidance"}
        and all(type(policy[key]) is int and policy[key] > 0 for key in ("excerpt_chars", "probe_bytes"))
        and ("max_paths" not in policy or type(policy["max_paths"]) is int and 1 <= policy["max_paths"] <= MAX_FILES)
        and ("keep_unapplied" not in policy or policy["keep_unapplied"] is True and "max_paths" in policy)
        and ("anchor_windows" not in policy or ("max_paths" in policy and type(policy["anchor_windows"]) is int
                                                and 1 <= policy["anchor_windows"] <= MAX_FILES))
        and _valid_guidance(policy["guidance"])
    )


def _supports_reserved_edit_scope():
    from llmcore.agents.cognitive.hosted_tools import run_hosted_darwin_tools

    return "select_tool_names" in inspect.signature(run_hosted_darwin_tools).parameters


def _require_reserved_edit_rejection():
    from llmcore.agents.cognitive.hosted_replay import HostedProposalRejection

    try:
        HostedProposalRejection(status=_RESERVED_EDIT_REJECTION, detail=_MISSING_EDIT)
    except ValueError as exc:
        raise ValueError("The installed llmcore cannot restore Darwin reserved edit corrections") from exc


def _valid_turn_history_bytes(value):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    return type(value) is int and 0 <= value <= MAX_HANDOFF_BYTES


def _valid_turn_history(policy):
    return (
        isinstance(policy, dict) and policy.keys() - {"max_turns"} == {"max_bytes", "guidance"}
        and _valid_turn_history_bytes(policy["max_bytes"]) and policy["max_bytes"] > 0
        and ("max_turns" not in policy or (type(policy["max_turns"]) is int and policy["max_turns"] > 1))
        and _valid_guidance(policy["guidance"])
    )


def read_darwin_binding(binding):
    if not isinstance(binding, dict) or set(binding) - {
        "post_edit_evidence", "draft_check_feedback", "revision_context", "read_redirect", "phase_steering",
        "follow_history", "tool_budget_guidance", "edit_tool_reserve", "apply_edit_tool_reserve", "narrow_edit_corrections",
        "reserve_until_required_paths_edited",
        "edit_correction_evidence", "scope_reserved_edit_decisions", "correct_reserved_edit_proposals",
        "narrow_excess_inspection_corrections", "correct_inline_edit_proposals",
        "correct_argument_continuation",
        "complete_verified_draft", "finish_after_verified_draft", "finish_after_verified_cutoff",
        "max_draft_repair_turns", "show_spend_availability",
        "focus_draft_repair_paths",
        "reuse_numbered_read_probe_bytes", "max_fully_reused_read_batches",
        "retain_numbered_reads_after_edit",
        "max_phase_input_tokens", "pool_input_fallback", "turn_history", "continue_after_limit", "scope_limit_continuation",
        "continue_after_argument_rejection",
        "anchor_repair_feedback", "anchor_repair_retries", "direct_anchor_repair", "revisioned_line_patches",
        "workflow_reader", "observe_source_reads", "recall_source_reads", "preserve_original_assignment",
        RETRY_OMIT_CONFIRMED_READS,
        LIVE_SOURCE_LIMITS, LIVE_SOURCE_OWNED_FIRST, GREP_SOURCE_POLICY, ARCHIVED_GREP_SOURCE_POLICY, VERIFY_RETRY_SOURCES,
    } != set(_ENGINE_ARGS):
        raise ValueError("Invalid recorded Darwin worker binding")
    descriptor = binding["descriptor"]
    batch_limit = descriptor.get("native_calls_per_reply") if isinstance(descriptor, dict) else None
    repairs = descriptor.get("max_proposal_repairs", 0) if isinstance(descriptor, dict) else None
    if (
        type(batch_limit) is not int or batch_limit < 1
        or type(repairs) is not int or repairs < 0 or ("max_proposal_repairs" in descriptor and not repairs)
        or descriptor.get("protocol") != (_REPAIR_PROTOCOL if repairs else _BATCH_PROTOCOL if batch_limit > 1 else _PROTOCOL)
        or descriptor.get("recovery") != "host_phase_replay" or descriptor.get("tools") != "host_native"
        or descriptor.get("reflection_mode", "on_action") not in ("always", "on_action", "on_failure")
        or ("reflect_initial_context" in descriptor and descriptor["reflect_initial_context"] is not True)
        or ("require_final_answer" in descriptor and descriptor["require_final_answer"] is not True)
        or ("finalize_on_tool_limit" in descriptor and descriptor["finalize_on_tool_limit"] is not True)
        or ("allow_host_handoff" in descriptor and (
            descriptor["allow_host_handoff"] is not True or descriptor.get("finalize_on_tool_limit") is not True
        ))
        or ("compact_context" in descriptor and descriptor["compact_context"] is not True)
        or ("compact_observation_actions" in descriptor and (
            descriptor["compact_observation_actions"] is not True or descriptor.get("compact_context") is not True
        ))
        or ("project_history_results" in descriptor and descriptor["project_history_results"] is not True)
        or ("project_history_context" in descriptor and descriptor["project_history_context"] is not True)
        or (LIVE_SOURCE_LIMITS in binding) != ("prepare_history_results" in descriptor)
        or (LIVE_SOURCE_LIMITS in binding and (
            not valid_live_limits(binding[LIVE_SOURCE_LIMITS])
            or descriptor.get("prepare_history_results") is not True
            or descriptor.get("project_history_results") is not True
        ))
        or any(binding[key] is not True or LIVE_SOURCE_LIMITS not in binding
               for key in (GREP_SOURCE_POLICY, LIVE_SOURCE_OWNED_FIRST, ARCHIVED_GREP_SOURCE_POLICY, VERIFY_RETRY_SOURCES)
               if key in binding)
        or (ARCHIVED_GREP_SOURCE_POLICY in binding and GREP_SOURCE_POLICY not in binding)
        or ("history_limits" in descriptor and (
            not descriptor["history_limits"] or not _valid_history_limits(descriptor["history_limits"])
            or ("retry_excerpt_chars" in descriptor["history_limits"] and not descriptor.get("retry_history_iterations"))
        ))
        or ("retry_history_iterations" in descriptor and (
            type(descriptor["retry_history_iterations"]) is not int or descriptor["retry_history_iterations"] < 1
        ))
        or ("retry_excerpt_keep_tail" in descriptor and (
            descriptor["retry_excerpt_keep_tail"] is not True
            or "retry_excerpt_chars" not in descriptor.get("history_limits", {})
        ))
        or ("max_phase_input_tokens" in binding and (
            type(binding["max_phase_input_tokens"]) is not int or binding["max_phase_input_tokens"] < 1
        ))
        or ("pool_input_fallback" in binding and ("max_phase_input_tokens" not in binding
            or not isinstance(binding["pool_input_fallback"], str) or not re.fullmatch("[a-f0-9]{64}", binding["pool_input_fallback"])))
        or binding["planning_mode"] not in ("always", "first", "complex_only", "on_failure")
        or any(type(binding[key]) is not int or binding[key] < 1 for key in _LIMITS)
        or ("workflow_reader" in binding and (
            binding["workflow_reader"] is not True or binding.keys() - _REVIEW_BINDING_FIELDS
            or descriptor.get("allow_host_handoff")
        ))
        or ("recall_source_reads" in binding and binding["recall_source_reads"] is not True)
        or ("preserve_original_assignment" in binding and binding["preserve_original_assignment"] is not True)
        or ("observe_source_reads" in binding and binding["observe_source_reads"] is not True)
        or (RETRY_OMIT_CONFIRMED_READS in binding and (
            binding[RETRY_OMIT_CONFIRMED_READS] is not True or not descriptor.get("retry_history_iterations")
            or not (binding.get("workflow_reader") or binding.get("observe_source_reads"))
        ))
        or ("anchor_repair_feedback" in binding and binding["anchor_repair_feedback"] is not True)
        or ("revisioned_line_patches" in binding and binding["revisioned_line_patches"] is not True)
        or ("anchor_repair_retries" in binding and (
            type(binding["anchor_repair_retries"]) is not int or binding["anchor_repair_retries"] < 1
            or not binding.get("anchor_repair_feedback")
        ))
        or ("direct_anchor_repair" in binding and (
            binding["direct_anchor_repair"] is not True or not binding.get("anchor_repair_retries")
        ))
        or ("max_draft_repair_turns" in binding and (
            type(binding["max_draft_repair_turns"]) is not int or binding["max_draft_repair_turns"] < 1
        ))
        or ("post_edit_evidence" in binding and not _valid_edit_evidence(binding["post_edit_evidence"]))
        or ("revision_context" in binding and not _valid_revision_context(binding["revision_context"]))
        or ("read_redirect" in binding and (
            not repairs or not isinstance(redirect := binding["read_redirect"], dict)
            or redirect.keys() - {"guidance", "matching"} != {"probe_bytes", "excerpt_chars"}
            or any(type(redirect[key]) is not int or redirect[key] < 1 for key in ("probe_bytes", "excerpt_chars"))
            or ("guidance" in redirect and not _valid_guidance(redirect["guidance"]))
            or ("matching" in redirect and redirect["matching"] != NUMBERED_MATCHING)
        ))
        or ("draft_check_feedback" in binding and binding["draft_check_feedback"] != DRAFT_CHECK_FEEDBACK)
        or ("reuse_numbered_read_probe_bytes" in binding and (
            type(binding["reuse_numbered_read_probe_bytes"]) is not int
            or binding["reuse_numbered_read_probe_bytes"] < 1 or descriptor["native_calls_per_reply"] < 2
        ))
        or ("max_fully_reused_read_batches" in binding and (
            type(binding["max_fully_reused_read_batches"]) is not int or binding["max_fully_reused_read_batches"] < 1
            or "reuse_numbered_read_probe_bytes" not in binding
        ))
        or ("retain_numbered_reads_after_edit" in binding and (
            binding["retain_numbered_reads_after_edit"] is not True
            or not (binding.get("read_redirect") or binding.get("reuse_numbered_read_probe_bytes"))
        ))
        or ("phase_steering" in binding and binding["phase_steering"] is not True)
        or ("show_spend_availability" in binding and binding["show_spend_availability"] is not True)
        or ("follow_history" in binding and (
            not _valid_follow_history(binding["follow_history"])
            or (binding["follow_history"].get("recall_source_reads") and not binding.get("recall_source_reads"))
        ))
        or ("turn_history" in binding and not _valid_turn_history(binding["turn_history"]))
        or ("continue_after_limit" in binding and binding["continue_after_limit"] is not True)
        or ("continue_after_argument_rejection" in binding and (
            binding["continue_after_argument_rejection"] is not False or not binding.get("continue_after_limit")
        ))
        or ("scope_limit_continuation" in binding and (
            binding["scope_limit_continuation"] is not True or not binding.get("continue_after_limit")
            or "turn_history" not in binding
        ))
        or ("tool_budget_guidance" in binding and not _valid_guidance(binding["tool_budget_guidance"]))
        or ("edit_tool_reserve" in binding and (
            not repairs or type(binding["edit_tool_reserve"]) is not int
            or not 0 < binding["edit_tool_reserve"] < binding["max_tool_attempts"]
        ))
        or ("apply_edit_tool_reserve" in binding and (
            binding["apply_edit_tool_reserve"] is not True or "edit_tool_reserve" not in binding
        ))
        or ("reserve_until_required_paths_edited" in binding and (
            binding["reserve_until_required_paths_edited"] is not True or "edit_tool_reserve" not in binding
        ))
        or ("narrow_edit_corrections" in binding and (
            binding["narrow_edit_corrections"] is not True or "edit_tool_reserve" not in binding
        ))
        or ("narrow_excess_inspection_corrections" in binding and (
            ((narrow_inspections := binding["narrow_excess_inspection_corrections"]) is not True
             and narrow_inspections != "repeated")
            or (narrow_inspections == "repeated" and repairs < 2)
            or not binding.get("narrow_edit_corrections") or not binding.get("revision_context")
        ))
        or ("scope_reserved_edit_decisions" in binding and (
            binding["scope_reserved_edit_decisions"] is not True or "edit_tool_reserve" not in binding
        ))
        or ("correct_reserved_edit_proposals" in binding and (
            binding["correct_reserved_edit_proposals"] is not True or not binding.get("scope_reserved_edit_decisions")
        ))
        or ("correct_inline_edit_proposals" in binding and (
            binding["correct_inline_edit_proposals"] is not True or not binding.get("narrow_edit_corrections")
        ))
        or ("correct_argument_continuation" in binding and (
            binding["correct_argument_continuation"] is not True or not binding.get("scope_limit_continuation") or not repairs
        ))
        or ("complete_verified_draft" in binding and binding["complete_verified_draft"] is not True)
        or ("finish_after_verified_draft" in binding and binding["finish_after_verified_draft"] is not True)
        or ("finish_after_verified_cutoff" in binding and binding["finish_after_verified_cutoff"] is not True)
        or ("focus_draft_repair_paths" in binding and (
            binding["focus_draft_repair_paths"] is not True or "max_draft_repair_turns" not in binding
        ))
        or ("edit_correction_evidence" in binding and (
            not (binding.get("narrow_edit_corrections") or binding.get("scope_reserved_edit_decisions"))
            or not _valid_edit_correction_evidence(binding["edit_correction_evidence"])
        ))
    ):
        raise ValueError("Invalid recorded Darwin worker binding")
    return binding


def _valid_follow_history(history):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    return (
        isinstance(history, dict)
        and history.keys() - {"guidance", "recall_source_reads"} == {"source_digest", "text", "quoted_messages", "max_bytes"}
        and isinstance(history["source_digest"], str) and re.fullmatch("[a-f0-9]{64}", history["source_digest"])
        and type(history["max_bytes"]) is int and 0 < history["max_bytes"] <= MAX_HANDOFF_BYTES
        and isinstance(history["text"], str) and 0 < len(history["text"].encode()) <= history["max_bytes"]
        and type(history["quoted_messages"]) is int and history["quoted_messages"] > 0
        and ("guidance" not in history or _valid_guidance(history["guidance"]))
        and ("recall_source_reads" not in history or history["recall_source_reads"] is True)
    )


def member_engine(opened, ordinal):
    if "member_engines" not in opened:
        return None
    bindings = opened["member_engines"]
    if not isinstance(bindings, list) or len(bindings) != len(opened["items"]):
        raise ValueError("Engine bindings require an entry for every worker")
    value = bindings[ordinal - 1]
    return read_darwin_binding(value) if value is not None else None


def fresh_worker_engines(engines, count, worktrees):
    if not isinstance(engines, list) or len(engines) != count or any(
        name not in (None, "lite", "darwin") for name in engines
    ):
        raise ValueError("Choose lite or darwin for each fresh assignment in member_engines")
    if "darwin" in engines and (
        not isinstance(worktrees, list) or len(worktrees) != count
        or any(engine == "darwin" and not checkout for engine, checkout in zip(engines, worktrees, strict=True))
    ):
        raise ValueError("Select a managed worktree for each Darwin worker")
    return ["darwin" if name == "darwin" else None for name in engines]


def darwin_writer_binding(policy, *, pooled, checked, required_edit, iterations):
    """Project the admitted worker policy into one approved writer assignment."""
    engine = dict(policy)
    if not pooled:
        engine.pop("pool_input_fallback", None)
    engine.pop("apply_edit_tool_reserve", None)
    repair_turns = min(engine.pop("max_draft_repair_turns", 0), iterations - 1)
    if checked:
        engine["draft_check_feedback"] = DRAFT_CHECK_FEEDBACK
        if repair_turns:
            engine["max_draft_repair_turns"] = repair_turns
    if "edit_tool_reserve" in engine and required_edit:
        engine["apply_edit_tool_reserve"] = True
    if not required_edit:
        engine.pop("reserve_until_required_paths_edited", None)
        engine.pop("correct_reserved_edit_proposals", None)
        engine.pop("correct_inline_edit_proposals", None)
        engine.pop("correct_argument_continuation", None)
    if not (checked and required_edit):
        engine.pop("complete_verified_draft", None)
        engine.pop("finish_after_verified_draft", None)
        engine.pop("finish_after_verified_cutoff", None)
    if not (checked and required_edit and repair_turns):
        engine.pop("focus_draft_repair_paths", None)
    return engine


def _supports_darwin_workers(client):
    return (
        callable(getattr(client, "describe_hosted_tool_engine", None))
        and callable(getattr(client, "run_hosted_tool_engine", None))
        and getattr(client, "supports_saved_buffered_tool_results", False) is True
    )


def supports_hosted_source_history(describe) -> bool:
    return {"project_history_results", "project_history_context"} <= inspect.signature(describe).parameters.keys()


def admit_darwin_binding(client, config, runtime=None, *, guarded=False, pooled=False, workflow_reader=False):
    if not _supports_darwin_workers(client):
        raise ValueError("Darwin workers require llmcore with hosted tool replay and saved native responses")

    from llmcore.agents.cognitive.hosted_replay import HostedProposalRejection
    from llmcore.agents.cognitive.hosted_tools import HostedToolModelRequest

    from wairu.sessions.darwin_stream import reflection_context_enabled

    describe = client.describe_hosted_tool_engine
    phase_steering = config.get("phase_steering", True)
    if type(phase_steering) is not bool:
        raise ValueError("Set wairu.swarm_darwin.phase_steering to true or false")
    show_tool_budget = config.get("show_tool_budget", False)
    if type(show_tool_budget) is not bool:
        raise ValueError("Set wairu.swarm_darwin.show_tool_budget to true or false")
    show_tool_budget = show_tool_budget and hasattr(HostedToolModelRequest, "budget")
    show_spend = config.get("show_spend_availability", True)
    if type(show_spend) is not bool:
        raise ValueError("Set wairu.swarm_darwin.show_spend_availability to true or false")
    reflection_mode = config.get("reflection_mode", "on_action")
    policy = {"reflection_mode": reflection_mode} if reflection_mode != "on_action" else {}
    if reflection_context_enabled(
        config, supported="reflect_initial_context" in inspect.signature(describe).parameters,
        scope="wairu.swarm_darwin",
    ):
        policy["reflect_initial_context"] = True
    for setting in ("require_final_answer", "compact_context", "finalize_on_tool_limit"):
        value = config.get(setting, False)
        if type(value) is not bool:
            raise ValueError(f"Set wairu.swarm_darwin.{setting} to true or false")
        if value:
            policy[setting] = True
    compact_actions = config.get("compact_observation_actions", False)
    if type(compact_actions) is not bool:
        raise ValueError("Set wairu.swarm_darwin.compact_observation_actions to true or false")
    if compact_actions and policy.get("compact_context"):
        policy["compact_observation_actions"] = True
    history_supported = supports_hosted_source_history(describe)
    retire_history = config.get("retire_stale_tool_sources", history_supported)
    if type(retire_history) is not bool:
        raise ValueError("Set wairu.swarm_darwin.retire_stale_tool_sources to true or false")
    scope_limits = None
    if retire_history:
        if not history_supported:
            raise ValueError("[wairu.swarm_darwin].retire_stale_tool_sources requires llmcore with hosted history projection")
        policy.update(project_history_results=True, project_history_context=True)
        if "prepare_history_results" in inspect.signature(describe).parameters:
            scope_limits = live_limits(config, scope="source", section="wairu.swarm_darwin")
            if scope_limits:
                policy["prepare_history_results"] = True
    retire_grep = config.get(GREP_SOURCE_POLICY, True)
    if type(retire_grep) is not bool:
        raise ValueError(f"Set wairu.swarm_darwin.{GREP_SOURCE_POLICY} to true or false")
    retire_archived_grep = config.get(ARCHIVED_GREP_SOURCE_POLICY, True)
    if type(retire_archived_grep) is not bool:
        raise ValueError(f"Set wairu.swarm_darwin.{ARCHIVED_GREP_SOURCE_POLICY} to true or false")
    prefer_owned = config.get(LIVE_SOURCE_OWNED_FIRST, True)
    if type(prefer_owned) is not bool:
        raise ValueError(f"Set wairu.swarm_darwin.{LIVE_SOURCE_OWNED_FIRST} to true or false")
    verify_retry_sources = config.get(VERIFY_RETRY_SOURCES, True)
    if type(verify_retry_sources) is not bool:
        raise ValueError(f"Set wairu.swarm_darwin.{VERIFY_RETRY_SOURCES} to true or false")
    batch_limit = config.get("max_calls_per_reply", 1)
    if type(batch_limit) is not int or batch_limit < 1:
        raise ValueError("Set wairu.swarm_darwin.max_calls_per_reply to a positive integer")
    if batch_limit > 1:
        policy["max_calls_per_reply"] = batch_limit
    repairs = config.get("max_proposal_repairs", 0)
    if type(repairs) is not int or repairs < 0:
        raise ValueError("Set wairu.swarm_darwin.max_proposal_repairs to a nonnegative integer")
    draft_repair_turns = config.get("max_draft_repair_turns", 0)
    if type(draft_repair_turns) is not int or draft_repair_turns < 0:
        raise ValueError("Set wairu.swarm_darwin.max_draft_repair_turns to a nonnegative integer")
    focus_draft_paths = config.get("focus_draft_repair_paths", False)
    if type(focus_draft_paths) is not bool:
        raise ValueError("Set wairu.swarm_darwin.focus_draft_repair_paths to true or false")
    skip_failed_synthesis = config.get("skip_failed_draft_synthesis", False)
    if type(skip_failed_synthesis) is not bool:
        raise ValueError("Set wairu.swarm_darwin.skip_failed_draft_synthesis to true or false")
    if (skip_failed_synthesis and draft_repair_turns and policy.get("finalize_on_tool_limit")
            and "allow_host_handoff" in inspect.signature(describe).parameters):
        policy["allow_host_handoff"] = True
    if repairs:
        policy["max_proposal_repairs"] = repairs
    edit_reserve = config.get("reserve_edit_tool_positions", 0)
    if type(edit_reserve) is not int or edit_reserve < 0:
        raise ValueError("Set wairu.swarm_darwin.reserve_edit_tool_positions to a nonnegative integer")
    reserve_required_paths = config.get("reserve_until_required_paths_edited", True)
    if type(reserve_required_paths) is not bool:
        raise ValueError("Set wairu.swarm_darwin.reserve_until_required_paths_edited to true or false")
    narrow = config.get("narrow_edit_corrections", False)
    if type(narrow) is not bool:
        raise ValueError("Set wairu.swarm_darwin.narrow_edit_corrections to true or false")
    narrow_excess = config.get("narrow_excess_inspection_corrections", False)
    if type(narrow_excess) is not bool:
        raise ValueError("Set wairu.swarm_darwin.narrow_excess_inspection_corrections to true or false")
    scope_edits = config.get("scope_reserved_edit_decisions", False)
    if type(scope_edits) is not bool:
        raise ValueError("Set wairu.swarm_darwin.scope_reserved_edit_decisions to true or false")
    correct_reserved = config.get("correct_reserved_edit_proposals", False)
    if type(correct_reserved) is not bool:
        raise ValueError("Set wairu.swarm_darwin.correct_reserved_edit_proposals to true or false")
    correct_inline = config.get("correct_inline_edit_proposals", False)
    if type(correct_inline) is not bool:
        raise ValueError("Set wairu.swarm_darwin.correct_inline_edit_proposals to true or false")
    correct_argument_continuation = config.get("correct_argument_continuation", False)
    if type(correct_argument_continuation) is not bool:
        raise ValueError("Set wairu.swarm_darwin.correct_argument_continuation to true or false")
    complete_verified = config.get("complete_verified_draft", False)
    if type(complete_verified) is not bool:
        raise ValueError("Set wairu.swarm_darwin.complete_verified_draft to true or false")
    finish_verified = config.get("finish_after_verified_draft", False)
    if type(finish_verified) is not bool:
        raise ValueError("Set wairu.swarm_darwin.finish_after_verified_draft to true or false")
    finish_cutoff = config.get("finish_after_verified_cutoff", False)
    if type(finish_cutoff) is not bool:
        raise ValueError("Set wairu.swarm_darwin.finish_after_verified_cutoff to true or false")
    edit_excerpt_chars = config.get("edit_correction_excerpt_chars", 0)
    edit_probe_bytes = config.get("edit_correction_probe_bytes", 0)
    edit_max_paths = config.get("edit_correction_max_paths", 4)
    edit_anchor_windows = config.get("edit_correction_anchor_windows", 3)
    keep_unapplied = config.get("edit_correction_keep_unapplied", True)
    if type(edit_max_paths) is not int or not 0 <= edit_max_paths <= MAX_FILES:
        raise ValueError(f"Set wairu.swarm_darwin.edit_correction_max_paths to an integer from 0 to {MAX_FILES}")
    if type(edit_anchor_windows) is not int or not 0 <= edit_anchor_windows <= MAX_FILES:
        raise ValueError(f"Set wairu.swarm_darwin.edit_correction_anchor_windows to an integer from 0 to {MAX_FILES}")
    if type(keep_unapplied) is not bool:
        raise ValueError("Set wairu.swarm_darwin.edit_correction_keep_unapplied to true or false")
    if (
        any(type(value) is not int or value < 0 for value in (edit_excerpt_chars, edit_probe_bytes))
        or (edit_excerpt_chars and not edit_probe_bytes)
    ):
        raise ValueError("Set nonnegative Darwin edit correction limits and a positive probe size when excerpts are enabled")
    tool_attempts = config.get("max_tool_attempts")
    history_limits = config.get("history_limits", {})
    if not _valid_history_limits(history_limits):
        raise ValueError("Set wairu.swarm_darwin.history_limits fields to positive integers")
    if history_limits:
        policy["history_limits"] = history_limits
    retry_history = config.get("retry_history_iterations", 0)
    if type(retry_history) is not int or retry_history < 0:
        raise ValueError("Set wairu.swarm_darwin.retry_history_iterations to a nonnegative integer")
    if "retry_excerpt_chars" in history_limits and not retry_history:
        raise ValueError("Set retry_history_iterations to enable Darwin retry excerpts")
    if "retry_excerpt_keep_tail" in config and type(config["retry_excerpt_keep_tail"]) is not bool:
        raise ValueError("Set wairu.swarm_darwin.retry_excerpt_keep_tail to true or false")
    if retry_history:
        supported = inspect.signature(describe).parameters
        if "retry_history_iterations" not in supported:
            raise ValueError("Darwin context retries require llmcore's hosted history projection")
        policy["retry_history_iterations"] = retry_history
        tail_supported = "retry_excerpt_keep_tail" in supported
        if "retry_excerpt_chars" in history_limits and config.get("retry_excerpt_keep_tail", tail_supported):
            if not tail_supported:
                raise ValueError("Darwin retry tails require llmcore with hosted tail excerpts")
            policy["retry_excerpt_keep_tail"] = True
    input_limit = config.get("max_phase_input_tokens", 0)
    if type(input_limit) is not int or input_limit < 0:
        raise ValueError("Set wairu.swarm_darwin.max_phase_input_tokens to a nonnegative integer")
    if input_limit:
        from llmcore.context.recovery import ContextRecovery

        if not hasattr(ContextRecovery, "max_input_tokens"):
            raise ValueError("Darwin input limits require native llmcore input limits")
    pool_input_fallback = config.get("pool_input_fallback", False)
    if type(pool_input_fallback) is not bool:
        raise ValueError("Set wairu.swarm_darwin.pool_input_fallback to a boolean")
    pool_input_policy = None
    if pool_input_fallback and pooled:
        settings = client.routing.settings()
        if (not guarded or not input_limit or not settings.get("reroute_on_context_overflow")
                or not getattr(client, "supports_guarded_pool_input_recovery", False)):
            raise ValueError("Darwin pool input fallback requires a guarded cap, context rerouting and supporting llmcore")
        pool_input_policy = contract_digest(settings)
    turn_history_bytes = config.get("turn_history_bytes", 0)
    if not _valid_turn_history_bytes(turn_history_bytes):
        raise ValueError("Set wairu.swarm_darwin.turn_history_bytes within the llmcore handoff byte limit")
    turn_history_turns = config.get("turn_history_turns", 1)
    if type(turn_history_turns) is not int or turn_history_turns < 1:
        raise ValueError("Set wairu.swarm_darwin.turn_history_turns to a positive integer")
    continue_after_limit = config.get("continue_after_limit", False)
    if type(continue_after_limit) is not bool:
        raise ValueError("Set wairu.swarm_darwin.continue_after_limit to true or false")
    continue_after_arguments = config.get("continue_after_argument_rejection", True)
    if type(continue_after_arguments) is not bool:
        raise ValueError("Set wairu.swarm_darwin.continue_after_argument_rejection to true or false")
    anchor_feedback = config.get("anchor_repair_feedback", False)
    if type(anchor_feedback) is not bool:
        raise ValueError("Set wairu.swarm_darwin.anchor_repair_feedback to true or false")
    anchor_retries = config.get("anchor_repair_retries", 1)
    if type(anchor_retries) is not int or anchor_retries < 0:
        raise ValueError("Set wairu.swarm_darwin.anchor_repair_retries to a nonnegative integer")
    direct_anchor_repair = config.get("direct_anchor_repair", True)
    if type(direct_anchor_repair) is not bool:
        raise ValueError("Set wairu.swarm_darwin.direct_anchor_repair to true or false")
    line_patches = config.get("revisioned_line_patches", True)
    if type(line_patches) is not bool:
        raise ValueError("Set wairu.swarm_darwin.revisioned_line_patches to true or false")
    scope_limit_continuation = config.get("scope_limit_continuation", False)
    if type(scope_limit_continuation) is not bool:
        raise ValueError("Set wairu.swarm_darwin.scope_limit_continuation to true or false")
    scope_limit_continuation = bool(
        scope_limit_continuation and continue_after_limit and turn_history_bytes and _supports_reserved_edit_scope()
    )
    evidence_paths = config.get("post_edit_evidence_paths", 0)
    if type(evidence_paths) is not int or evidence_paths < 0:
        raise ValueError("Set wairu.swarm_darwin.post_edit_evidence_paths to a nonnegative integer")
    revision_paths = config.get("revision_context_paths", 0)
    revision_ranges = config.get("revision_context_ranges", 2)
    if type(revision_paths) is not int or revision_paths < 0 or type(revision_ranges) is not int or revision_ranges < 1:
        raise ValueError("Set revision_context_paths to a nonnegative integer and revision_context_ranges to a positive integer")
    repeated_read_chars = config.get("repeated_read_excerpt_chars", 0)
    if type(repeated_read_chars) is not int or repeated_read_chars < 0:
        raise ValueError("Set wairu.swarm_darwin.repeated_read_excerpt_chars to a nonnegative integer")
    probe_bytes = config.get("redirect_read_probe_bytes", 0)
    excerpt_chars = config.get("redirect_read_excerpt_chars", 0)
    reuse_probe_bytes = config.get("reuse_numbered_read_probe_bytes", 0)
    full_batch_limit = config.get("max_fully_reused_read_batches", 1)
    retain_numbered_reads = config.get("retain_numbered_reads_after_edit", True)
    if type(retain_numbered_reads) is not bool:
        raise ValueError("Set wairu.swarm_darwin.retain_numbered_reads_after_edit to true or false")
    if any(type(value) is not int or value < 0 for value in (probe_bytes, excerpt_chars, reuse_probe_bytes)):
        raise ValueError("Set the Darwin read reuse and redirect budgets to nonnegative integers")
    if type(full_batch_limit) is not int or full_batch_limit < 0:
        raise ValueError("Set wairu.swarm_darwin.max_fully_reused_read_batches to a nonnegative integer")
    if reuse_probe_bytes:
        from llmcore.agents.cognitive.hosted_replay import HostedPhaseReceipt, HostedReplay

        if "reused_call_ids" not in HostedPhaseReceipt.model_fields or not hasattr(HostedReplay, "reuse_effect"):
            raise ValueError("The installed llmcore cannot reuse numbered reads in a native batch")
    try:
        descriptor = describe("darwin", replayable=True, **policy)
    except TypeError as exc:
        raise ValueError("The installed llmcore cannot bind this Darwin worker policy") from exc
    evidence = {}
    read_redirect = probe_bytes and excerpt_chars and repairs and read_redirect_rejection() is not None
    reserve = {}
    if repairs and edit_reserve and type(tool_attempts) is int and tool_attempts > 1:
        reserve["edit_tool_reserve"] = min(edit_reserve, tool_attempts - 1)
        if reserve_required_paths:
            reserve["reserve_until_required_paths_edited"] = True
        if narrow and "allowed_tools" in HostedProposalRejection.model_fields:
            reserve["narrow_edit_corrections"] = True
            if narrow_excess and revision_paths and repairs > 1:
                reserve["narrow_excess_inspection_corrections"] = "repeated"
            if correct_inline:
                _require_reserved_edit_rejection()
                reserve["correct_inline_edit_proposals"] = True
        if scope_edits:
            if not _supports_reserved_edit_scope():
                raise ValueError("The installed llmcore cannot scope Darwin's reserved edit decisions")
            reserve["scope_reserved_edit_decisions"] = True
    if correct_reserved:
        if not reserve.get("scope_reserved_edit_decisions"):
            raise ValueError("Darwin reserved edit correction requires scoped decisions, reserved edit positions and proposal repairs")
        _require_reserved_edit_rejection()
        reserve["correct_reserved_edit_proposals"] = True
    if correct_argument_continuation and scope_limit_continuation and repairs:
        try:
            _require_reserved_edit_rejection()
        except ValueError:
            # Older engines can keep the scoped edit without the extra correction.
            pass
        else:
            reserve["correct_argument_continuation"] = True
    edit_evidence = edit_excerpt_chars and (reserve.get("narrow_edit_corrections") or reserve.get("scope_reserved_edit_decisions"))
    if evidence_paths or revision_paths or read_redirect or show_tool_budget or edit_evidence or turn_history_bytes:
        from wairu.integrations.grimoire_runtime import bundled_runtime

        runtime = runtime or bundled_runtime()
        if turn_history_bytes:
            evidence["turn_history"] = {
                "max_bytes": turn_history_bytes, "guidance": runtime.capture_spell(_TURN_HISTORY_SPELL, system=True),
                **({"max_turns": turn_history_turns} if turn_history_turns > 1 else {}),
            }
        if show_tool_budget:
            evidence["tool_budget_guidance"] = runtime.capture_spell(_TOOL_BUDGET_SPELL, system=True)
        if evidence_paths:
            guidance = runtime.capture_spell(_EDIT_EVIDENCE_SPELL, system=True)
            evidence["post_edit_evidence"] = {"max_paths": evidence_paths, "guidance": guidance}
        if revision_paths:
            guidance = runtime.capture_spell(_REVISION_CONTEXT_SPELL, system=True)
            evidence["revision_context"] = {
                "max_paths": revision_paths, "max_ranges": revision_ranges, "guidance": guidance,
                **({"repeated_read_excerpt_chars": repeated_read_chars} if repeated_read_chars else {}),
            }
        if read_redirect:
            guidance = runtime.capture_spell(_READ_REDIRECT_SPELL, system=True)
            if not _valid_guidance(guidance) or read_redirect_rejection(guidance["text"]) is None:
                raise ValueError("Darwin read redirection requires one printable line of Grimoire guidance")
            evidence["read_redirect"] = {
                "probe_bytes": probe_bytes, "excerpt_chars": excerpt_chars, "guidance": guidance,
                "matching": NUMBERED_MATCHING,
            }
        if edit_evidence:
            evidence["edit_correction_evidence"] = {
                "excerpt_chars": edit_excerpt_chars, "probe_bytes": edit_probe_bytes,
                "guidance": runtime.capture_spell(_EDIT_CORRECTION_SPELL, system=True),
                **({"max_paths": edit_max_paths} if edit_max_paths else {}),
                **({"keep_unapplied": True} if edit_max_paths and keep_unapplied else {}),
                **({"anchor_windows": edit_anchor_windows} if anchor_feedback and edit_max_paths and edit_anchor_windows else {}),
            }
    recall_source_reads = config.get("recall_source_reads", False)
    if type(recall_source_reads) is not bool:
        raise ValueError("Set wairu.swarm_darwin.recall_source_reads to true or false")
    preserve_assignment = config.get("preserve_original_assignment", False)
    if type(preserve_assignment) is not bool:
        raise ValueError("Set wairu.swarm_darwin.preserve_original_assignment to true or false")
    observe_reads = config.get("observe_source_reads", False)
    if type(observe_reads) is not bool:
        raise ValueError("Set wairu.swarm_darwin.observe_source_reads to true or false")
    omit_confirmed_reads = config.get(RETRY_OMIT_CONFIRMED_READS, True)
    if type(omit_confirmed_reads) is not bool:
        raise ValueError(f"Set wairu.swarm_darwin.{RETRY_OMIT_CONFIRMED_READS} to true or false")
    return read_darwin_binding({
        **{key: config.get(key) for key in (*_LIMITS, "planning_mode")},
        "descriptor": descriptor,
        **({LIVE_SOURCE_LIMITS: scope_limits} if scope_limits else {}),
        **({VERIFY_RETRY_SOURCES: True} if scope_limits and verify_retry_sources else {}),
        **({LIVE_SOURCE_OWNED_FIRST: True} if scope_limits and prefer_owned else {}),
        **({GREP_SOURCE_POLICY: True} if scope_limits and retire_grep else {}),
        **({ARCHIVED_GREP_SOURCE_POLICY: True} if scope_limits and retire_grep and retire_archived_grep else {}),
        **({"recall_source_reads": True} if recall_source_reads else {}),
        **({"preserve_original_assignment": True} if preserve_assignment else {}),
        **({"observe_source_reads": True} if observe_reads else {}),
        **({"workflow_reader": True} if workflow_reader else {}),
        **({RETRY_OMIT_CONFIRMED_READS: True} if omit_confirmed_reads and retry_history
           and (workflow_reader or observe_reads) else {}),
        **({"max_phase_input_tokens": input_limit} if input_limit else {}),
        **({"pool_input_fallback": pool_input_policy} if pool_input_policy else {}),
        **({"continue_after_limit": True} if continue_after_limit else {}),
        **({"continue_after_argument_rejection": False} if continue_after_limit and not continue_after_arguments else {}),
        **({"anchor_repair_feedback": True} if anchor_feedback else {}),
        **({"anchor_repair_retries": anchor_retries} if anchor_feedback and anchor_retries else {}),
        **({"direct_anchor_repair": True} if anchor_feedback and anchor_retries and direct_anchor_repair else {}),
        **({"revisioned_line_patches": True} if line_patches else {}),
        **({"scope_limit_continuation": True} if scope_limit_continuation else {}),
        **({"phase_steering": True} if phase_steering else {}),
        **({"show_spend_availability": True} if guarded and show_spend else {}),
        **({"max_draft_repair_turns": draft_repair_turns} if draft_repair_turns else {}),
        **({"focus_draft_repair_paths": True} if focus_draft_paths and draft_repair_turns else {}),
        **({"reuse_numbered_read_probe_bytes": reuse_probe_bytes} if reuse_probe_bytes and batch_limit > 1 else {}),
        **({"max_fully_reused_read_batches": full_batch_limit}
           if full_batch_limit and reuse_probe_bytes and batch_limit > 1 else {}),
        **({"retain_numbered_reads_after_edit": True}
           if retain_numbered_reads and (read_redirect or (reuse_probe_bytes and batch_limit > 1)) else {}),
        **({"complete_verified_draft": True} if complete_verified else {}),
        **({"finish_after_verified_draft": True} if finish_verified else {}),
        **({"finish_after_verified_cutoff": True} if finish_cutoff else {}),
        **reserve,
        **evidence,
    })


def admit_workflow_darwin_binding(client, config, runtime):
    options = set(_LIMITS) | set(_DESCRIPTOR_OPTIONS) | {
        "planning_mode", "max_calls_per_reply", "max_phase_input_tokens", "show_spend_availability", "show_tool_budget",
        RETRY_OMIT_CONFIRMED_READS,
    }
    settings = {key: value for key, value in config.items() if key in options}
    settings["phase_steering"] = False
    settings["retire_stale_tool_sources"] = False
    settings["revisioned_line_patches"] = False
    binding = admit_darwin_binding(client, settings, runtime, guarded=True, workflow_reader=True)
    require_darwin_descriptor(client, binding)
    return binding


def require_darwin_descriptor(client, binding):
    if not _supports_darwin_workers(client):
        raise ValueError("The installed llmcore cannot reopen this Darwin worker")
    if binding.get("anchor_repair_retries"):
        from llmcore.agents.cognitive.hosted_replay import HostedReplay

        if "retry_rejected_tool" not in HostedReplay.__dataclass_fields__:
            raise ValueError("Darwin anchor repair retries require llmcore with rejected tool position recovery")
        if binding.get("direct_anchor_repair") and "direct_rejected_tool_retry" not in HostedReplay.__dataclass_fields__:
            raise ValueError("Direct Darwin anchor repair requires llmcore with direct rejected tool retries")
    if binding.get("workflow_reader") and (
        getattr(client, "supports_saved_guarded_streams", False) is not True
        or "observe_tool_results" not in inspect.signature(client.chat).parameters
    ):
        raise ValueError("Darwin workflow reviews require saved native tool-result observations")
    if binding.get("observe_source_reads") and (
        getattr(client, "supports_saved_stream_tool_results", False) is not True
        or "observe_tool_results" not in inspect.signature(client.chat).parameters
    ):
        raise ValueError("Darwin source receipts require llmcore tool-result observations")
    descriptor = binding["descriptor"]
    policy = {key: descriptor[key] for key in _DESCRIPTOR_OPTIONS if key in descriptor}
    if descriptor["native_calls_per_reply"] > 1:
        policy["max_calls_per_reply"] = descriptor["native_calls_per_reply"]
    try:
        current = client.describe_hosted_tool_engine("darwin", replayable=True, **policy)
    except (AttributeError, TypeError) as exc:
        raise ValueError("The installed llmcore cannot reopen this Darwin worker policy") from exc
    if current != descriptor:
        raise ValueError("The admitted Darwin prompts changed")
    return policy


def validate_member_engines(opened, worktrees, routes):
    if "member_engines" not in opened:
        return
    from wairu.sessions.swarm_continuations import continuation_records
    from wairu.sessions.swarm_submissions import admitted_draft_check

    sources = continuation_records(opened)
    effect = opened.get("parent_effect") or {}
    for ordinal in range(1, len(opened["items"]) + 1):
        if (engine := member_engine(opened, ordinal)) is None:
            continue
        route = routes[ordinal - 1] if routes else None
        checkout = worktrees and worktrees[ordinal - 1]
        if engine.get("workflow_reader"):
            review = effect.get("review") or {}
            if (checkout or "workflow" not in effect or sources or isinstance(route, CodingPool)
                    or not opened.get("worker_transport")
                    or opened["member_engines"] != review.get("member_engines")
                    or len(review.get("files", ())) != len(opened["items"])):
                raise ValueError("A Darwin reader requires its approved workflow file scope")
        elif not checkout:
            raise ValueError("A Darwin writer requires its approved worktree")
        if (not pinned_route(route) or not route.destination_bindings()
                or not (opened.get("worker_checkpoint") or opened.get("worker_transport"))):
            raise ValueError("Darwin requires a pinned route and recorded model phases")
        if isinstance(route, CodingPool) and not (opened.get("budget_id") and opened.get("worker_transport")):
            raise ValueError("Darwin pools require an admitted guarded budget")
        if engine.get("show_spend_availability") and not opened.get("budget_id"):
            raise ValueError("Darwin spending context requires an admitted workspace budget")
        history = engine.get("follow_history")
        if (bool(history) != (ordinal <= len(sources))
                or (history and (history["source_digest"] != sources[ordinal - 1]["history"]["digest"]
                                 or history["quoted_messages"] > sources[ordinal - 1]["history"]["messages"]))):
            raise ValueError("Darwin follow-up history differs from the admitted source")
        if "draft_check_feedback" in engine and not admitted_draft_check(opened, ordinal):
            raise ValueError("Darwin draft feedback needs an admitted writer check")
        if engine.get("finish_after_verified_cutoff") and (
            "draft_check_feedback" not in engine or ordinal not in required_edit_members(opened)
        ):
            raise ValueError("Darwin cutoff completion requires a checked writer with an admitted required edit")
        if "max_draft_repair_turns" in engine and (
            "draft_check_feedback" not in engine or engine["max_draft_repair_turns"] >= opened["policy"]["iterations"]
        ):
            raise ValueError("Darwin draft repairs require a checked writer and a remaining turn allowance")
        if "focus_draft_repair_paths" in engine and ordinal not in required_edit_members(opened):
            raise ValueError("Focused Darwin draft repair requires an admitted required edit")
        if bool(engine.get("apply_edit_tool_reserve")) != (
            "edit_tool_reserve" in engine and ordinal in required_edit_members(opened)
        ):
            raise ValueError("The Darwin edit reserve requires an admitted required-edit assignment")


def phase_identity(request):
    return {
        "request_id": request.request_id,
        "operation": request.operation,
        "input_sha256": request.input_sha256,
    }


def _tool_limit_finalization(receipts, binding, operation):
    return (
        operation == "cognitive.finalize" and binding["descriptor"].get("finalize_on_tool_limit") is True
        and _remaining_tool_positions(receipts, binding) == 0
    )


def _decision_budget(receipts, binding, operation):
    if operation != "cognitive.think" or "tool_budget_guidance" not in binding:
        return None
    positions = _remaining_tool_positions(receipts, binding)
    return {"tool_positions": positions, "later_model_requests": binding["max_model_attempts"] - len(receipts.steps) - 1}


def valid_darwin_budget(budget):
    return (isinstance(budget, dict) and budget.keys() == {"tool_positions", "later_model_requests"}
            and all(type(value) is int and value >= 0 for value in budget.values()))


def valid_darwin_limit_reason(reason):
    return isinstance(reason, str) and reason in _LIMIT_FINALIZATIONS


def _remaining_tool_positions(receipts, binding, *, before=None):
    consumed = sum(
        len(row["calls"]) - len(row.get("darwin_reply", {}).get("reused_call_ids", ()))
        for step, row in receipts.steps.items() if before is None or step < before
    )
    retries = binding.get("anchor_repair_retries", 0)
    if not retries:
        return binding["max_tool_attempts"] - consumed
    rejected = sum(
        len(row["calls"]) == 1 and unapplied_anchor_rejection(receipts, step, row["calls"][0])
        for step, row in receipts.steps.items() if before is None or step < before
    )
    return binding["max_tool_attempts"] - consumed + min(retries, rejected)


def _fully_reused_read_batch(phase):
    calls = phase.get("calls", ())
    return len(calls) > 1 and len(calls) == len(phase.get("darwin_reply", {}).get("reused_call_ids", ()))


def _allows_fully_reused_read_batch(receipts, binding):
    limit = binding.get("max_fully_reused_read_batches", 0)
    return bool(limit and sum(_fully_reused_read_batch(row) for row in receipts.steps.values()) < limit)


def _previous_read_batch_reused(receipts, step):
    phase = receipts.steps.get(step - 1, {})
    return _fully_reused_read_batch(phase) and all(
        tool_outcome_ok(call["name"], receipts.results[receipts.call_key(step - 1, call["id"])]["result"])
        for call in phase["calls"]
    )


def _unreserved_tool_positions(receipts, binding, *, before=None):
    if not binding.get("apply_edit_tool_reserve"):
        return None
    pending = pending_reserved_edit_paths(receipts, before=before)
    if pending == [] or (pending is None and any(
        (before is None or row["step"] < before) and row["executed"]
        and (name := row["result"]["tool_name"]) in _WRITE_TOOLS and tool_outcome_ok(name, row["result"])
        for row in receipts.results.values()
    )):
        return None
    return max(0, _remaining_tool_positions(receipts, binding, before=before) - binding["edit_tool_reserve"])


def _argument_editor_at(receipts, step, operation):
    editor = receipts.opened.get("darwin_argument_editor")
    if editor and operation == "cognitive.think" and all(
        row["darwin_input"]["operation"] != "cognitive.think" or row["darwin_reply"].get("proposal_rejection")
        for index, row in receipts.steps.items() if index < step
    ):
        return editor["tool"]
    return None


def _reserved_edit_decision(receipts, binding, step, operation):
    if _argument_editor_at(receipts, step, operation):
        return True
    if operation == "cognitive.think" and receipts.opened.get("darwin_limit_edit_focus") and not any(
        ordinal < step and row["darwin_input"]["operation"] == "cognitive.think"
        for ordinal, row in receipts.steps.items()
    ):
        return True
    return (
        bool(binding.get("scope_reserved_edit_decisions")) and operation == "cognitive.think"
        and _remaining_tool_positions(receipts, binding, before=step) > 0
        and _unreserved_tool_positions(receipts, binding, before=step) == 0
    )


def _exceeds_unreserved(calls, allowance):
    return allowance is not None and sum(call["name"] not in _WRITE_TOOLS for call in calls) > allowance


def _inspection_budget_message(allowance):
    return f"Only {allowance} tool positions are available for inspections before the required edit. "


def _narrow_inspection_correction(receipts, binding, allowance, attempt):
    if allowance is None or not binding.get("narrow_edit_corrections"):
        return False
    if allowance == 0:
        return True
    if not (policy := binding.get("narrow_excess_inspection_corrections")):
        return False
    if policy == "repeated":
        if "darwin_repair_of" not in attempt:
            return False
        prior = receipts.steps.get(attempt["step"] - 1, {}).get("darwin_reply", {}).get("proposal_rejection") or {}
        if (prior.get("status") != "tool_attempt_limit" or prior.get("allowed_tools")
                or not prior["detail"].startswith(_inspection_budget_message(allowance))):
            return False
    return any(
        entry["editable"] and any(page["rows"] for page in entry["reads"])
        for entry in attempt.get("darwin_revision_context", {}).get("files", ())
    )


def _identical_edits(edits):
    return isinstance(edits, list) and bool(edits) and all(
        isinstance(edit, dict) and isinstance(old := edit.get("old"), str) and old and old == edit.get("new")
        for edit in edits
    )


def _identical_patch(call):
    arguments = call["arguments"]
    if call["name"] == "patch_file":
        old = arguments.get("old_string")
        return isinstance(old, str) and bool(old) and old == arguments.get("new_string")
    if call["name"] == "edit_file":
        return _identical_edits(arguments.get("edits"))
    if call["name"] == PATCH_FILES:
        files = arguments.get("files")
        return isinstance(files, list) and bool(files) and all(
            isinstance(file, dict) and "content" not in file and "move_to" not in file and not file.get("delete")
            and _identical_edits(file.get("edits")) for file in files
        )
    return False


def _can_correct_edit_decision(receipts, attempt):
    binding = receipts.worker.engine
    return bool(attempt.get("darwin_reserved_edit_tools") and (
        binding.get("correct_reserved_edit_proposals") or (
            binding.get("correct_argument_continuation")
            and not attempt.get("guarded_input")
            and _argument_editor_at(receipts, attempt["step"], "cognitive.think") is not None
        )
    ))


def _inline_editors(receipts, binding, step, operation):
    if not binding.get("correct_inline_edit_proposals") or operation != "cognitive.think":
        return ()
    for previous in range(step - 1, -1, -1):
        row = receipts.steps.get(previous, {})
        rejection = row.get("darwin_reply", {}).get("proposal_rejection")
        if not rejection:
            break
        if editors := rejection.get("allowed_tools"):
            if rejection["status"] in {"tool_attempt_limit", _RESERVED_EDIT_REJECTION}:
                return tuple(editors)
            break
        if "darwin_repair_of" not in row:
            break
    return ()


def _reserved_edit_correction(receipts, request, attempt, calls, text, *, inline=False):
    binding = receipts.worker.engine
    used_repairs = sum("darwin_repair_of" in phase for phase in receipts.steps.values())
    if not inline and (
        not _can_correct_edit_decision(receipts, attempt) or request.ordinal >= binding["max_model_attempts"]
        or used_repairs >= binding["descriptor"].get("max_proposal_repairs", 0)
    ):
        return None
    if calls and all(_identical_patch(call) for call in calls):
        return _IDENTICAL_EDIT
    if not calls and (inline or (not request.repair_of and text.strip())):
        answer = re.search(r"(?:^|\n)Final Answer:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
        if worker_escalation(answer.group(1).strip() if answer else text) is None:
            return _MISSING_EDIT
    return None


def _phase_input(
    request, evidence, revisions, binding, redirected, budget, unreserved, edit_page=None, available=None,
    *, pending_edits=None, reused_read_batch=False, reduced_history=False,
):
    messages = list(request.messages)
    if not messages or messages[-1].role != "user":
        from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused

        raise AdviceModelRefused("engine_prompt_unsupported")
    prompt = messages.pop().content
    if reduced_history:
        prompt = request.reduced_history_prompt
        if not prompt:
            raise UnsettledTurn("replay_changed", "Darwin no longer renders the admitted shorter history")
    if revisions:
        sources = {key: value for key, value in revisions.items() if key != "content_sha256"}
        prompt += "\n\n" + render_revision_context(sources, binding["revision_context"])
    if redirected:
        prompt += "\n\nSaved numbered excerpts for this correction:\n" + json.dumps(
            redirected, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
        )
    if budget is not None:
        prompt += (
            f"\n\nNative tool positions remaining: {budget['tool_positions']}. "
            f"Model requests remaining after this one: {budget['later_model_requests']}.\n"
            + binding["tool_budget_guidance"]["text"]
        )
    if available is not None:
        prompt += f"\n\nShared spending available at preparation · {format_usd(available)}. Check funds at dispatch."
    if unreserved is not None:
        prompt += f"\n\nTool positions available for inspections before the required edit: {unreserved}."
    if pending_edits:
        prompt += "\n\nRequired files without a settled net edit: " + json.dumps(pending_edits, ensure_ascii=True)
    if reused_read_batch:
        prompt += (
            "\n\nThe preceding read batch returned previously saved numbered rows after checking their revisions. "
            "Use those rows to advance the task, or request a different range when more evidence is needed."
        )
    if edit_page:
        guidance = binding["edit_correction_evidence"]["guidance"]["text"]
        if isinstance(edit_page, list):
            prompt += "\n\nEach saved window is specific to its listed path and revision."
        if binding.get("revisioned_line_patches") and any(tool.name == PATCH_FILES for tool in request.tools):
            prompt += (
                "\n\nFor a whole-line change, patch_files can use line_edits with inclusive start_line and end_line, "
                "and a lines array of replacement rows. Use verified numbered rows and their exact expected_revision."
            )
        prompt += "\n\n" + guidance + "\n" + json.dumps(edit_page, ensure_ascii=True, sort_keys=True)
    system = "\n\n".join(message.content for message in messages if message.role == "system")
    if guidance := binding.get("follow_history", {}).get("guidance"):
        system = "\n\n".join((system, guidance["text"]))
    if evidence:
        guidance = binding["post_edit_evidence"]["guidance"]["text"]
        system = "\n\n".join((system, render_edit_evidence(guidance, evidence["files"])))
    inputs = [message for message in messages if message.role != "system"]
    return prompt, system, inputs


def _read_message_id(receipts, step, call_id):
    return uuid5(NAMESPACE_URL, f"wairu:{receipts.id}:{step}:{call_id}").hex


def _observed_numbered_result(binding, result):
    if not result or not result.get("success") or not isinstance(page := result.get("result"), dict):
        return False
    name = result["tool_name"]
    if binding.get("workflow_reader"):
        return name == "read_file_lines" and bool(page.get("lines"))
    if not binding.get("observe_source_reads") or "draft_check" in page:
        return False
    if name == "read_file_lines":
        return result.get("file_page") is True and numbered_page_handoff(page) is not None
    return bool(name == "read_file_ranges" and result.get("classify_source_ranges") is True
                and any(numbered_page_handoff(item) is not None for item in page.get("results", ())))


def _native_read_results(receipts, step):
    for source, reply in receipts.steps.items():
        if source >= step:
            continue
        results = []
        for call in reply["calls"]:
            saved = receipts.results.get(receipts.call_key(source, call["id"]))
            result = saved["result"] if saved else None
            if saved and saved.get("executed") and _observed_numbered_result(receipts.worker.engine, result):
                results.append((call, result))
        if results:
            yield source, results


def _retry_read_feedback(receipts, step, request, feedback):
    from wairu.sessions.darwin_findings import darwin_history_rows
    from wairu.sessions.swarm_reads import fully_confirmed_read_feedback

    alternate = request.reduced_history_prompt
    if not feedback or not alternate:
        return feedback
    rows = list(darwin_history_rows([{"content": alternate}]))
    if not rows:
        return feedback
    retained_calls = set()
    for row in rows:
        result = row.get("tool_result")
        if isinstance(result, dict):
            if isinstance(call_id := result.get("tool_call_id"), str):
                retained_calls.add(call_id)
            if isinstance(calls := result.get("calls"), list):
                retained_calls.update(call["effect_id"] for call in calls
                                      if isinstance(call, dict) and isinstance(call.get("effect_id"), str))
    context = "\n".join([alternate, *(msg.content for msg in request.messages[:-1] if msg.role != "system")])
    candidates = []
    for source, results in _native_read_results(receipts, step):
        for call, _ in results:
            identifier = _read_message_id(receipts, source, call["id"])
            if identifier in feedback and call["id"] not in retained_calls and f"wairu-read:{identifier}" not in context:
                candidates.append(identifier)
    try:
        omitted = fully_confirmed_read_feedback(receipts.worker, candidates)
    except sqlite3.OperationalError as exc:
        if not _is_contention(exc):
            raise
        return feedback
    return [identifier for identifier in feedback if identifier not in omitted]


def _history_source_projectors(receipts, archives, live_sources=None):
    from wairu.sessions.handoff_summary import json_line
    from wairu.sessions.swarm_source_retirement import (
        coding_source_revisions,
        retire_archived_source_text,
        retire_native_read_payload,
    )

    prepared_step = None
    current, checked_edits, observed, projections = {}, {}, None, {}
    saved_live = None

    def refresh(ordinal):
        nonlocal prepared_step, current, checked_edits, observed, projections, saved_live
        step = ordinal - 1
        revisions = live_sources.revisions(step) if live_sources is not None else None
        if step != prepared_step or revisions != saved_live:
            prepared_step = step
            saved_live = revisions
            checked_edits = coding_source_revisions(receipts, step)
            # These revisions are backed by the phase receipt, separate from native edit results.
            current = checked_edits if live_sources is None else checked_edits | {
                live_sources.root / path: (revision, True) for path, revision in revisions.items()
            }
            observed = None
            projections = {}
        return step

    def project_result(ordinal, tool, result):
        nonlocal observed
        if result.is_error:
            return None
        if tool == "grep" and live_sources is not None:
            step = refresh(ordinal)
            return live_sources.project_grep(step, result, checked_edits)
        if tool not in {"read_file_lines", "read_file_ranges"}:
            return None
        step = refresh(ordinal)
        if not current:
            return None
        if result.content.startswith("Saved numbered source lines · wairu-read:"):
            if observed is None:
                observed = {
                    _read_message_id(receipts, source, call["id"]): saved["result"]
                    for source, results in _native_read_results(receipts, step) for call, saved in results
                }
            payload = observed.get(result.content.partition("wairu-read:")[2])
        else:
            try:
                payload = json.loads(result.content)
            except (RecursionError, ValueError):
                return None
        if not isinstance(payload, dict):
            return None
        projected, retired = retire_native_read_payload(tool, payload, current, live_cursor=live_sources is not None)
        return json_line(projected) if retired else None

    def project_context(ordinal, field, text):
        if not archives:
            return None
        step = refresh(ordinal)
        inherited = live_sources.archived_revisions(step) if live_sources is not None else {}
        if not (current or inherited or (live_sources is not None and receipts.worker.engine.get(ARCHIVED_GREP_SOURCE_POLICY))):
            return None
        for archive in archives:
            if archive in text:
                if archive not in projections:
                    projection = retire_archived_source_text(
                        archive, inherited | current, refresh_cursors=bool(inherited),
                    )
                    projections[archive] = (
                        live_sources.project_archived_grep(step, projection) if live_sources is not None else projection
                    )
                text = text.replace(archive, projections[archive])
        return text

    return project_result, project_context


def _native_read_inputs(receipts, step, phase_input, retained):
    from llmcore.models import Message

    from wairu.sessions.tool_dispatch import format_tool_result_content

    prompt, system, inputs = phase_input
    context = "\n".join([prompt, *(message.content for message in inputs)])
    native, observed = [], []
    for source, results in _native_read_results(receipts, step):
        selected = []
        for call, result in results:
            identifier = _read_message_id(receipts, source, call["id"])
            keep = identifier in retained if retained is not None else f"wairu-read:{identifier}" in context
            if keep:
                selected.append((call, result, identifier))
        if not selected:
            continue
        request_id = uuid5(NAMESPACE_URL, f"wairu:{receipts.id}:{source}:read-proposal").hex
        proposed = Message(
            id=request_id, role="assistant", content="",
            tool_calls=[{"id": call["id"], "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["arguments"], sort_keys=True),
            }} for call, _, _ in selected],
        )
        feedback = [Message(
            id=identifier, role="tool", tool_call_id=call["id"],
            content=format_tool_result_content(json.loads(contract_bytes(result)), include_error_code=True),
        ) for call, result, identifier in selected]
        messages, pending = receipts.feedback(
            source, request_id, [result for _, result, _ in selected], [proposed, *feedback],
            observe=("read_file_lines", "read_file_ranges"),
        )
        native.extend(messages)
        observed.extend(pending)
    return (prompt, system, [*inputs, *native]), observed


def _redirect_context(receipts, step):
    previous = receipts.steps.get(step - 1, {}).get("darwin_read_redirect")
    if previous:
        return redirect_pages(receipts, step - 1, previous, receipts.worker.engine["read_redirect"]["excerpt_chars"])
    return None


def _redirect_record(pages):
    return None if pages is None else {
        "pages": len(pages), "excerpt_chars": sum(len(page["excerpt"]) for page in pages),
        "sha256": contract_digest(pages),
    }


def _redirect_detail(binding):
    return binding.get("read_redirect", {}).get("guidance", {}).get("text", DIRECTIVE)


def _edit_correction_record(page):
    if isinstance(page, list):
        return {
            "windows": [{"receipt": row["receipt"], "range": row["range"], "first_line": row["first_line"],
                         "rows": len(row["lines"])} for row in page],
            "content_sha256": contract_digest(page),
        }
    return None if page is None else {
        "receipt": page["receipt"], "range": page["range"], "rows": len(page["lines"]),
        "content_sha256": contract_digest(page),
    }


def _phase_context(phase_input, tools):
    prompt, system, inputs = phase_input
    schemas = json.dumps([tool.model_dump(mode="json") for tool in tools], separators=(",", ":"), ensure_ascii=False)
    return {
        "system_bytes": len(system.encode()),
        "user_bytes": len(prompt.encode()),
        "prior_message_bytes": sum(len(message.content.encode()) for message in inputs),
        "prior_messages": len(inputs),
        "tool_schema_bytes": len(schemas.encode()) if tools else 0,
        "tool_count": len(tools),
    }


def valid_darwin_context(summary, operation):
    return (
        isinstance(summary, dict) and summary.keys() == _CONTEXT_COUNTS
        and all(type(value) is int and 0 <= value < 2**63 for value in summary.values())
        and (not summary["prior_message_bytes"] or summary["prior_messages"] > 0)
        and bool(summary["tool_schema_bytes"]) == bool(summary["tool_count"])
        and (not summary["tool_count"] or operation == "cognitive.think")
    )


def phase_calls(receipts, step, calls):
    prefix = f"{receipts.id}/tool/{step + 1}"
    return [
        {"id": f"{prefix}/{position}" if len(calls) > 1 else prefix, "name": call.name, "arguments": call.arguments}
        for position, call in enumerate(calls, 1)
    ]


def _batch_blocker(receipts, step, call_id):
    for call in receipts.steps[step]["calls"]:
        if call["id"] == call_id:
            return None
        saved = receipts.results.get(receipts.call_key(step, call["id"]))
        if saved is None:
            raise ValueError("Darwin effects must settle in provider order")
        if not tool_outcome_ok(call["name"], saved["result"]):
            return call["id"]
    raise ValueError("The Darwin effect was not admitted")


def skipped_batch_result(call, blocker):
    return {
        "darwin_blocked_by": blocker, "executed": False, "pending": None,
        "result": {
            "tool_name": call["name"], "call_id": call["id"], "success": False, "result": None,
            "error_code": "batch_predecessor_failed", "error": "An earlier call in the native tool batch failed.",
        },
    }


def _read_reuse(receipts, step, call):
    decision = receipts.steps[step]
    for native, proposal in zip(decision["darwin_reply"]["tool_calls"], decision["calls"], strict=True):
        if proposal["id"] == call["id"]:
            return decision.get("darwin_reused_reads", {}).get(native["id"])
    return None


def reused_read_result(call, pages, references, *, current):
    result = {"tool_name": call["name"], "call_id": call["id"], "success": current}
    if not current:
        result["error"] = "The saved numbered page no longer matches the current file or read scope."
        result["result"] = None
    elif call["name"] == "read_file_lines":
        result["result"] = pages[0]
    else:
        result["result"] = {"results": pages}
    return {"darwin_reused_read": references, "executed": False, "pending": None, "result": result}


def validate_batch_event(receipts, kind, body):
    step = body.get("step")
    calls = receipts.steps.get(step, {}).get("calls", ())
    if len(calls) <= 1 and not ({"darwin_blocked_by", "darwin_reused_read"} & body.keys()):
        return
    call_id = body["result"]["call_id"] if kind == "tool.result" else body["call_id"]
    call = next((item for item in calls if item["id"] == call_id), None)
    if call is None or len(calls) <= 1:
        raise ValueError("The Darwin batch event lacks an admitted call")
    blocker = _batch_blocker(receipts, step, call_id)
    if blocker is None and "darwin_blocked_by" not in body:
        references = _read_reuse(receipts, step, call)
        if references is not None:
            key = receipts.call_key(step, call_id)
            if kind != "tool.result" or key in receipts.results or key in receipts.effects:
                raise ValueError("A reused numbered read cannot dispatch a native effect")
            pages = reused_numbered_pages(receipts, step, call, references)
            if type(current := body["result"].get("success")) is not bool or body != {
                "step": step, **reused_read_result(call, pages, references, current=current),
            }:
                raise ValueError("The reused Darwin read differs from the admitted saved pages")
        elif "darwin_reused_read" in body:
            raise ValueError("A reused numbered read requires an admitted saved page")
        return
    if kind != "tool.result" or blocker is None or body != {"step": step, **skipped_batch_result(call, blocker)}:
        raise ValueError("A blocked Darwin batch position cannot authorize or execute an effect")


def darwin_phase_session(turn, step):
    """Identify the completion store session for one recorded native phase."""
    return uuid5(NAMESPACE_URL, f"wairu:darwin-phase:{turn}:{step}").hex


def _phase_completion_key(session, retry, guarded):
    if guarded and retry:
        return uuid5(NAMESPACE_URL, f"wairu:darwin-phase-retry:{session}:{retry['sequence']}").hex
    return session


def combine_range_calls(calls):
    """Use the built-in numbered-range batch without changing the order of reads."""
    from wairu.plugins.builtin.files import READ_FILE_RANGES, READ_FILE_RANGES_LIMIT

    if not isinstance(calls, list) or len(calls) < 2:
        return None
    ranges, seen = [], set()
    for call in calls:
        if (
            not isinstance(call, dict) or set(call) != {"id", "name", "arguments"}
            or call["name"] != READ_FILE_RANGES
            or not isinstance(call["id"], str) or not call["id"].strip() or call["id"] in seen
            or not isinstance(arguments := call["arguments"], dict) or set(arguments) != {"ranges"}
            or not isinstance(rows := arguments["ranges"], list) or not rows
            or len(ranges) + len(rows) > READ_FILE_RANGES_LIMIT
            or any(not isinstance(row, dict) for row in rows)
        ):
            return None
        ranges.extend(rows)
        seen.add(call["id"])
    return {"id": calls[0]["id"], "name": READ_FILE_RANGES, "arguments": {"ranges": ranges}}


def project_phase(receipts, kind, body, sequence=None):
    """Validate both the append candidate and the reconstructed journal row."""
    from llmcore.agents.cognitive.hosted_replay import HostedPhaseReceipt

    from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT
    from wairu.sessions.pool_input import local_input_proof

    step = body["step"]
    prior = receipts.provider_attempt
    route = receipts.worker.route
    pool = route if isinstance(route, CodingPool) else None
    if pool and receipts.pool != pool:
        raise ValueError("Darwin phase requires its admitted pool")
    if kind == "attempt.pool_input_refused":
        engine = receipts.worker.engine
        if (body.keys() != {"step", "attempt_sequence", "rejection"} or pool is None or not engine.get("pool_input_fallback")
                or prior is None or receipts.inflight != step or body["attempt_sequence"] != prior["sequence"]
                or prior.get("darwin_context_retry")):
            raise ValueError("A Darwin pool input refusal requires its original capped phase")
        proof = local_input_proof(body["rejection"], engine.get("max_phase_input_tokens"))
        pool.offer({"provider": proof.provider, "instance": proof.instance, "model": proof.model})
        member = (proof.instance, proof.model)
        if member in receipts.darwin_pool_input_refusals:
            raise ValueError("A Darwin pool member already refused this phase")
        if sequence is not None:
            receipts.darwin_pool_input_refusals[member] = {**body, "sequence": sequence}
        return
    if kind == "context.retry.stopped":
        rejection = receipts.darwin_context_rejection
        if (not prior or not rejection or not rejection["retry_history"] or receipts.inflight != step
                or prior.get("darwin_context_retry") != rejection["sequence"] or body != {
                    "step": step, "attempt_sequence": prior["sequence"], "not_sent": True, "code": "retry_refused",
                    "reason": "The shortened Darwin request was refused before dispatch.",
                }):
            raise ValueError("Invalid Darwin context retry stop")
        if sequence is not None:
            receipts.darwin_context_rejection = {**rejection, "retry_history": False}
            receipts.inflight = None
        return
    if kind == "attempt.context_rejected":
        from llmcore.context.recovery import ChatInputRejection

        engine = receipts.worker.engine
        cap = engine.get("max_phase_input_tokens")
        retry_enabled = engine["descriptor"].get("retry_history_iterations")
        fields = {"step", "attempt_sequence", "rejection", "retry_history"}
        if _RETRY_READ_FEEDBACK in body:
            fields.add(_RETRY_READ_FEEDBACK)
            selected = body[_RETRY_READ_FEEDBACK]
            original = prior.get("observe_results", ()) if prior else ()
            if (not engine.get(RETRY_OMIT_CONFIRMED_READS) or body.get("retry_history") is not True
                    or not isinstance(selected, list) or len(selected) >= len(original)
                    or selected != [key for key in original if key in selected]):
                raise ValueError("The shorter Darwin retry has invalid native read feedback")
        if body.get("request_not_sent") is True:
            fields.add("request_not_sent")
            rejected = local_input_proof(body["rejection"], cap)
            if "preparation_source" in body["rejection"] and (
                "pool_refusal_sequence" not in body or body["retry_history"] is not False
            ):
                raise ValueError("A Darwin preparation stop requires the retained pool refusal")
            if "pool_refusal_sequence" in body:
                fields.add("pool_refusal_sequence")
                refusal = receipts.darwin_pool_input_refusals.get((rejected.instance, rejected.model), {})
                if (type(body["pool_refusal_sequence"]) is not int or body["pool_refusal_sequence"] != refusal.get("sequence")
                        or body["rejection"] != refusal.get("rejection")):
                    raise ValueError("Darwin pool stop refers to a different input refusal")
        else:
            rejected = ChatInputRejection(**body["rejection"])
        if pool:
            pool.offer({"provider": rejected.provider, "instance": rejected.instance, "model": rejected.model})
        elif (rejected.provider, rejected.instance, rejected.model) != (route.provider, route.instance, route.model):
            raise ValueError("Darwin context rejection names a different route")
        if (set(body) != fields
                or not (retry_enabled or cap)
                or not prior or receipts.inflight != step or body["attempt_sequence"] != prior["sequence"]
                or type(body["retry_history"]) is not bool
                or (body["retry_history"] and (not retry_enabled or receipts.darwin_context_rejection is not None))):
            raise ValueError("Invalid Darwin context rejection")
        if sequence is not None:
            record = {**body, "sequence": sequence}
            receipts.darwin_context_rejection = record
            receipts.pending_provider_retry = {**record, "source": "darwin_context"} if body["retry_history"] else None
            receipts.inflight = None
            receipts.blocked = None
        return
    if kind in {"attempt.capacity_retry", "attempt.owner_retry", "attempt.undispatched_retry"}:
        owner_retry = kind == "attempt.owner_retry"
        no_send = kind == "attempt.undispatched_retry"
        fields = {"step", "attempt_sequence", "observed_sequence"}
        if owner_retry:
            fields.add("retry_generation")
        if (
            body.keys() != fields or not prior or not prior.get("darwin_dispatch_sha256") or receipts.inflight is None
            or (kind == "attempt.capacity_retry" and not prior.get("capacity_queue"))
            or (no_send and not receipts.worker.guarded)
            or (owner_retry and (type(body["retry_generation"]) is not int
                or not prior["worker_generation"] < body["retry_generation"] <= receipts.worker.generation))
            or receipts.inflight != step or body["attempt_sequence"] != prior["sequence"]
            or body["observed_sequence"] != (receipts.tail if sequence is None else sequence - 1)
        ):
            raise ValueError("Invalid Darwin phase retry receipt")
        if sequence is not None:
            source = "spend_ledger" if no_send else "capacity_queue" if not owner_retry else None
            receipts.pending_provider_retry = {**body, "sequence": sequence, **({"source": source} if source else {})}
            receipts.inflight = None
            receipts.blocked = None
        return

    identity = body["darwin_input"]
    binding = read_darwin_binding(receipts.worker.engine)
    repair_limit = binding["descriptor"].get("max_proposal_repairs", 0)
    if (
        not receipts.opened or receipts.closed or type(step) is not int or step != len(receipts.steps)
        or step >= binding["max_model_attempts"]
        or not isinstance(identity, dict) or set(identity) != {"request_id", "operation", "input_sha256"}
        or identity["request_id"] != f"{receipts.id}/model/{step + 1}" or identity["operation"] not in _PHASES
        or not isinstance(identity["input_sha256"], str) or not re.fullmatch("[a-f0-9]{64}", identity["input_sha256"])
    ):
        raise ValueError("Darwin phase does not match its recorded worker turn")
    if kind == "attempt.started":
        if output_limited_answer(receipts.steps.get(step - 1, {})):
            raise ValueError("A settled Darwin output cutoff ends this turn")
        completion = body.get("completion", {})
        limits = binding.get(LIVE_SOURCE_LIMITS)
        if bool(limits) != (LIVE_SOURCE_RECEIPT in body) or (
            limits and not valid_live_source_receipt(receipts, step, body[LIVE_SOURCE_RECEIPT], limits)
        ):
            raise ValueError("Darwin phase has invalid worktree source revisions")
        guarded = receipts.worker.guarded
        retry = receipts.pending_provider_retry
        session = darwin_phase_session(receipts.id, step)
        fields = {"key", "session", "store", "stream", "runtime"}
        if guarded:
            fields.add("spend")
        rejected = receipts.steps.get(step - 1, {}).get("darwin_reply", {}).get("proposal_rejection")
        input_binding = body.get("guarded_input")
        prompt_digest = body.get("darwin_steered_prompt_sha256")
        steering = binding.get("phase_steering") and receipts.worker.steering
        if (
            (steering and not receipts._valid_input(step, input_binding))
            or (not steering and "guarded_input" in body)
            or bool(input_binding) != ("darwin_steered_prompt_sha256" in body)
            or (input_binding and (not isinstance(prompt_digest, str) or not re.fullmatch("[a-f0-9]{64}", prompt_digest)))
        ):
            raise ValueError("Invalid recorded Darwin steering input")
        if (
            {"darwin_read_group", "darwin_reused_reads"} & body.keys() or receipts.inflight is not None or not all(
                receipts.call_key(step - 1, proposal["id"]) in receipts.results
                for proposal in receipts.steps.get(step - 1, {}).get("calls", ())
            )
            or type(body.get("worker_generation")) is not int
            or not receipts.worker.origin <= body["worker_generation"] <= receipts.worker.generation
            or set(completion) != fields
            or completion["key"] != _phase_completion_key(session, retry, guarded)
            or not isinstance(completion["session"], dict) or completion["session"].get("session_id") != session
            or completion["session"].get("digest") is not None
            or type(completion["stream"]) is not bool or not isinstance(completion["store"], str)
            or (guarded and (completion["spend"] is not True or not completion["stream"]))
            or completion["runtime"] != contract_digest(receipts.worker.route.record())
        ):
            raise ValueError("Darwin cannot open a phase before the previous operation settles")
        if observed := body.get("observe_results"):
            if not set(observed) <= {
                _read_message_id(receipts, source, call["id"])
                for source, results in _native_read_results(receipts, step) for call, _ in results
            }:
                raise ValueError("Darwin read observations must identify earlier recorded numbered reads")
        digest = body.get("darwin_dispatch_sha256")
        if "darwin_dispatch_sha256" in body and (not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)):
            raise ValueError("Invalid Darwin dispatch input digest")
        if "capacity_queue" in body and (body["capacity_queue"] is not True or not completion["stream"] or not digest):
            raise ValueError("Invalid Darwin queue tracking evidence")
        if (bool(binding.get("show_spend_availability")) != ("darwin_spend_available" in body)
                or ("darwin_spend_available" in body and (
                    not guarded or type(body["darwin_spend_available"]) is not int or body["darwin_spend_available"] < 0
                ))):
            raise ValueError("Invalid recorded Darwin spending context")
        if retry is not None:
            frozen = {key: value for key, value in prior.items() if key not in {"sequence", "worker_generation", "owner_retry_sequence"}}
            if guarded:
                frozen["completion"] = {**frozen["completion"], "key": completion["key"]}
            if retry.get("source") == "darwin_context":
                before, after = prior["darwin_context"], body["darwin_context"]
                replaced = {"user_bytes": before["user_bytes"]}
                if _RETRY_READ_FEEDBACK in retry:
                    frozen["observe_results"] = retry[_RETRY_READ_FEEDBACK]
                    for key in ("prior_message_bytes", "prior_messages"):
                        if after[key] >= before[key]:
                            raise ValueError("Omitting confirmed Darwin reads must shorten the native feedback")
                        replaced[key] = before[key]
                if (after["user_bytes"] >= before["user_bytes"]
                        or {**after, **replaced} != before):
                    raise ValueError("The Darwin context retry changed more than its admitted history and read feedback")
                frozen.update(darwin_context=after, darwin_dispatch_sha256=digest, darwin_context_retry=retry["sequence"])
                if input_binding:
                    frozen["darwin_steered_prompt_sha256"] = prompt_digest
            expected = {**frozen, "worker_generation": body["worker_generation"], "owner_retry_sequence": retry["sequence"]}
            if body != expected or body["worker_generation"] < retry.get("retry_generation", 0):
                raise ValueError("The recovered Darwin phase differs from its original dispatch")
        elif "owner_retry_sequence" in body or "darwin_context_retry" in body:
            raise ValueError("Darwin phase retry lacks its original authorization receipt")
        if ("darwin_repair_of" in body) != (rejected is not None) or (
            rejected is not None and (
                type(body["darwin_repair_of"]) is not int or body["darwin_repair_of"] != step
                or identity["operation"] != "cognitive.think"
                or sum("darwin_repair_of" in row for row in receipts.steps.values()) >= repair_limit
            )
        ):
            raise ValueError("The Darwin proposal repair differs from its preceding rejection")
        evidence = post_edit_evidence(
            receipts, step, identity["operation"], binding.get("post_edit_evidence"),
        )
        revisions = revision_context(receipts, step, identity["operation"], binding.get("revision_context"))
        redirected = _redirect_record(_redirect_context(receipts, step))
        inline = _inline_editors(receipts, binding, step, identity["operation"])
        scoped = bool(inline) or _reserved_edit_decision(receipts, binding, step, identity["operation"])
        editors = body.get("darwin_reserved_edit_tools")
        if scoped != ("darwin_reserved_edit_tools" in body) or (scoped and (
            not isinstance(editors, list) or not editors
            or any(not isinstance(name, str) or name not in _WRITE_TOOLS for name in editors)
            or len(set(editors)) != len(editors)
            or (inline and set(editors) != set(inline))
            or not isinstance(context := body.get("darwin_context"), dict) or context.get("tool_count") != len(editors)
        )):
            raise ValueError("Darwin tool catalog differs from the reserved edit authority")
        if (editor := _argument_editor_at(receipts, step, identity["operation"])) and editors != [editor]:
            raise ValueError("Darwin argument correction changed its original editor")
        if "darwin_edit_correction_source" in body:
            policy = binding.get("edit_correction_evidence") or {}
            record = body["darwin_edit_correction_source"]
            page = (restore_edit_correction_windows(receipts, step, policy, record, scoped=scoped)
                    if policy.get("max_paths") else edit_correction_page(receipts, step, policy, scoped=scoped))
            if page is None or record != _edit_correction_record(page):
                raise ValueError("Darwin edit correction source differs from the recorded numbered page")
        tool_limit = _tool_limit_finalization(receipts, binding, identity["operation"])
        budget = _decision_budget(receipts, binding, identity["operation"])
        if (
            ("darwin_edit_evidence" in body) != (evidence is not None)
            or (evidence is not None and contract_digest(body["darwin_edit_evidence"]) != contract_digest(evidence))
            or ("darwin_context" in body and not valid_darwin_context(body["darwin_context"], identity["operation"]))
            or ("darwin_revision_context" in body) != (revisions is not None)
            or (revisions is not None and contract_digest(body["darwin_revision_context"]) != contract_digest(revisions))
            or ("darwin_tool_limit" in body) != tool_limit
            or (tool_limit and body["darwin_tool_limit"] is not True)
            or ("darwin_budget" in body) != (budget is not None)
            or (budget is not None and (not valid_darwin_budget(body["darwin_budget"]) or body["darwin_budget"] != budget))
            or body.get("darwin_redirect_context") != redirected
            or ("darwin_redirect_context" in body) != (redirected is not None)
        ):
            raise ValueError("Darwin phase context or evidence is invalid")
        if sequence is not None:
            receipts.inflight = step
            if retry is None or retry.get("source") != "spend_ledger":
                receipts.darwin_pool_input_refusals.clear()
            receipts.provider_attempt = {**body, "sequence": sequence}
            if limits:
                receipts.darwin_live_source_revisions[step] = body[LIVE_SOURCE_RECEIPT]
            receipts.pending_provider_retry = None
            if steering:
                receipts._step_inputs[step] = input_binding
            receipts.blocked = None
        return
    phase = HostedPhaseReceipt.model_validate_json(json.dumps(body["darwin_reply"], allow_nan=False))
    proposals = phase_calls(receipts, step, phase.tool_calls)
    if finish_fields := body.keys() & {"buffered_finish_reason", "stream_finish_reason"}:
        finish = "stream_finish_reason" if (prior or {}).get("completion", {}).get("stream") else "buffered_finish_reason"
        if (finish_fields != {finish} or body[finish] != "length" or receipts.worker.checkout is None
                or proposals or phase.proposal_rejection or phase.reused_call_ids):
            raise ValueError("A Darwin output cutoff requires a settled reply without executable proposals")
    reused_ids = getattr(phase, "reused_call_ids", ())
    reuse = body.get("darwin_reused_reads")
    if bool(reused_ids) != ("darwin_reused_reads" in body) or (
        reused_ids and (
            not binding.get("reuse_numbered_read_probe_bytes") or not isinstance(reuse, dict)
            or set(reuse) != set(reused_ids) or len(proposals) < 2
            or (len(reused_ids) == len(proposals) and not _allows_fully_reused_read_batch(receipts, binding))
            or any(call["name"] not in {"read_file_lines", "read_file_ranges"} for call in proposals)
        )
    ):
        raise ValueError("Darwin read reuse exceeds its allowance or lacks a saved page for an admitted call")
    fresh = []
    for native, call in zip(phase.tool_calls, proposals, strict=True):
        if native.id in reused_ids:
            reused_numbered_pages(receipts, step, call, reuse[native.id])
        else:
            fresh.append(call)
    rejection = getattr(phase, "proposal_rejection", None)
    allowed_tools = getattr(rejection, "allowed_tools", ())
    unreserved = _unreserved_tool_positions(receipts, binding)
    if rejection is not None and (
        not repair_limit or phase.operation != "cognitive.think" or phase.text or proposals or "darwin_read_group" in body
    ):
        raise ValueError("A rejected Darwin proposal cannot contain callable tools or answer text")
    if allowed_tools and rejection.status != _RESERVED_EDIT_REJECTION and (
        not _narrow_inspection_correction(receipts, binding, unreserved, prior or {})
        or rejection.status != "tool_attempt_limit" or not set(allowed_tools) <= _WRITE_TOOLS
    ):
        raise ValueError("A reduced Darwin correction must preserve the required edit allowance")
    if rejection is not None and rejection.status == _RESERVED_EDIT_REJECTION:
        inline = _inline_editors(receipts, binding, step, phase.operation)
        if (
            (prior or {}).get("step") != step or rejection.detail not in {_IDENTICAL_EDIT, _MISSING_EDIT}
            or set(allowed_tools) != set(inline)
            or (inline and set(prior.get("darwin_reserved_edit_tools", ())) != set(inline))
            or (not inline and (
                not _can_correct_edit_decision(receipts, prior)
                or step + 1 >= binding["max_model_attempts"]
                or (rejection.detail == _MISSING_EDIT and "darwin_repair_of" in prior)
            ))
        ):
            raise ValueError("Darwin reserved edit correction requires an admitted edit decision")
    if "darwin_proposal_issue" in body and (
        rejection is None or not valid_tool_proposal_issue(issue := body["darwin_proposal_issue"])
        or rejection.detail != format_tool_proposal_issue(issue)
    ):
        raise ValueError("Darwin's saved schema issue differs from its correction feedback")
    redirected = rejection is not None and rejection.status == "redundant_read"
    if ("darwin_read_redirect" in body) != redirected or (
        redirected and (not binding.get("read_redirect") or rejection.detail != _redirect_detail(binding)
                        or (prior and "darwin_repair_of" in prior)
                        or len(redirect_pages(receipts, step, body["darwin_read_redirect"], 0))
                        > READ_FILE_RANGES_LIMIT * binding["descriptor"]["native_calls_per_reply"])
    ):
        raise ValueError("Invalid Darwin read redirection")
    if "darwin_read_group" in body:
        combined = combine_range_calls(body["darwin_read_group"])
        if combined is None or contract_digest({"calls": [combined]}) != contract_digest({
            "calls": [call.model_dump(mode="json") for call in phase.tool_calls],
        }):
            raise ValueError("Darwin's grouped range reads differ from the admitted native feedback")
    if (
        receipts.inflight != step or not prior or identity != prior["darwin_input"]
        or body.get("darwin_repair_of") != prior.get("darwin_repair_of")
        or any(key in body for key in (
            "darwin_edit_evidence", "darwin_context", "darwin_revision_context", "darwin_tool_limit",
            "darwin_edit_correction_source", "darwin_reserved_edit_tools", "darwin_redirect_context",
            "darwin_budget", "darwin_spend_available", "guarded_input",
            "darwin_steered_prompt_sha256",
            LIVE_SOURCE_RECEIPT,
        ))
        or phase_identity(phase) != identity or body["attempt_sequence"] != prior["sequence"]
        or body["text"] != phase.text or body["calls"] != proposals
        or len(proposals) > binding["descriptor"]["native_calls_per_reply"]
        or _exceeds_unreserved(fresh, unreserved)
        or ("darwin_reserved_edit_tools" in prior
            and any(call["name"] not in prior["darwin_reserved_edit_tools"] for call in proposals))
        or len({call.id for call in phase.tool_calls}) != len(proposals)
        or (proposals and (phase.operation != "cognitive.think"
            or any(call["name"] not in _TOOLS and not (
                call["name"] == READ_WORKER_HISTORY and binding.get("recall_source_reads")
            ) for call in proposals)))
        or (fresh and len(fresh) > _remaining_tool_positions(receipts, binding))
        or not isinstance(usage := body.get("worker_usage"), dict) or set(usage) != set(receipts._USAGE_FIELDS)
        or any(value is not None and type(value) not in (str, int) for value in usage.values())
        or (usage["prompt_tokens"] or 0, usage["completion_tokens"] or 0) != (phase.prompt_tokens, phase.completion_tokens)
        or (not pool and (usage["adapter_provider"], usage["configured_instance"], usage["model"]) != (
            route.provider, route.instance, route.model,
        ))
        or not valid_model_usage(body.get("model_usage"))
        or (body["worker_estimated_cost_usd"] is not None and nonnegative_usd(body["worker_estimated_cost_usd"]) is None)
        or ("darwin_provider_recovered" in body and body["darwin_provider_recovered"] is not True)
    ):
        raise ValueError("Darwin reply differs from its admitted model phase")
    if receipts.worker.guarded:
        spend = body.get("spend")
        expected = {
            "attempt": prior["completion"]["key"], "model": usage["model"],
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
        }
        if pool:
            if not isinstance(spend, dict) or not isinstance(spend.get("attempt"), str):
                raise ValueError("Darwin reply lacks its pool spending receipt")
            pool.require_spend(spend, prior["completion"]["key"])
            expected.update(attempt=spend["attempt"], provider=usage["adapter_provider"], instance=usage["configured_instance"])
        if receipts.managed_budget_route:
            if not isinstance(spend, dict) or not valid_managed_charge_fields(spend):
                raise ValueError("Darwin reply lacks its managed OpenRouter settlement")
            expected.update(generation_sha256=spend["generation_sha256"], reported_fee_usd=spend["reported_fee_usd"])
        if (spend != expected or any(type(expected[key]) is not int or expected[key] < 0
                                     for key in ("prompt_tokens", "completion_tokens"))):
            raise ValueError("Darwin reply lacks the original phase's spending receipt")
    elif "spend" in body:
        raise ValueError("Unexpected Darwin phase spending receipt")
    if sequence is not None:
        receipts.steps[step] = body
        receipts.step_sequences[step] = sequence
        receipts.inflight = None
        receipts.blocked = None
        receipts.darwin_context_rejection = None
        receipts.darwin_pool_input_refusals.clear()


def darwin_argument_stop(receipts):
    """Prove that a typed rejection ended the hosted turn with every prior effect settled."""
    worker = getattr(receipts, "worker", None)
    binding = (worker.engine or {}) if worker is not None else {}
    step = max(receipts.steps, default=-1)
    last = receipts.steps.get(step, {})
    rejection = last.get("darwin_reply", {}).get("proposal_rejection", {})
    issue = last.get("darwin_proposal_issue")
    limit = (binding.get("descriptor") or {}).get("max_proposal_repairs", 0)
    if (not binding.get("continue_after_limit") or binding.get("continue_after_argument_rejection") is False
            or not worker.checkout or not limit or receipts.inflight is not None or receipts.cancelled
            or last.get("darwin_input", {}).get("operation") != "cognitive.think" or last.get("calls") or last.get("text")
            or rejection.get("status") != "invalid_tool_arguments"
            or not valid_tool_proposal_issue(issue) or issue["code"] != "argument_schema"
            or any(receipts.call_key(index, call["id"]) not in receipts.results
                   for index, phase in receipts.steps.items() for call in phase["calls"])):
        return None
    # The hosted loop stops when the turn has used its inline corrections,
    # or when the same diagnostic recurs within the current correction chain.
    sequence = receipts.step_sequences[step]
    if sum("darwin_repair_of" in phase for phase in receipts.steps.values()) >= limit:
        return sequence, issue
    while last.get("darwin_repair_of"):
        step -= 1
        last = receipts.steps[step]
        if last["darwin_reply"].get("proposal_rejection") == rejection:
            return sequence, issue
    return None


def darwin_argument_stop_notice(issue):
    return "Darwin stopped after rejecting an edit or inspection proposal. " + format_tool_proposal_issue(issue)


def validate_argument_editor_opening(receipts, db, opening):
    if "darwin_argument_editor" not in (opening or {}):
        return
    editor = opening["darwin_argument_editor"]
    checkout = receipts.worker.checkout
    sources = opening.get(OPENING_SOURCE_REVISIONS) or {}
    if (not isinstance(editor, dict) or editor.keys() != {"tool", "rejection"}
            or not isinstance(editor["tool"], str) or editor["tool"] not in _WRITE_TOOLS
            or type(editor["rejection"]) is not int or receipts.iteration < 1
            or opening.get("darwin_limit_edit_focus") is not True or checkout is None or len(checkout.owned) != 1
            or len(sources) != 1 or sources.get(checkout.owned[0].as_posix(), "missing") == "missing"):
        raise ValueError("A focused Darwin argument correction requires an exact owned source and editor")
    previous = receipts.worker.turn(receipts.iteration - 1)
    previous.load_in(db)
    issue = previous.boundary_argument_issue()
    if (not issue or issue.get("tool") != editor["tool"]
            or previous.closed.get("darwin_argument_stop_at") != editor["rejection"]):
        raise ValueError("The focused Darwin editor differs from the preceding terminal rejection")


def validate_darwin_argument_stop(receipts, body):
    source = body["darwin_argument_stop_at"]
    stop = darwin_argument_stop(receipts)
    if (not stop or type(source) is not int or source != stop[0] or body.get("tool_stop") != TOOL_REJECTED
            or body.get("response") != darwin_argument_stop_notice(stop[1])
            or {"darwin_limit_reason", "darwin_host_handoff", "verified_draft_completion", "output_truncated"} & body.keys()):
        raise ValueError("Darwin argument closure requires the exact terminal rejected proposal")


def validate_darwin_close(receipts, body):
    step = len(receipts.steps) - 1
    latest = receipts.steps.get(step, {})
    phase = latest.get("darwin_input", {}).get("operation")
    binding = receipts.worker.engine
    cutoff = output_limited_answer(latest)
    if "darwin_verified_draft_stop" in body:
        setting = "finish_after_verified_cutoff" if cutoff else "finish_after_verified_draft"
        phases = {"cognitive.think", "cognitive.finalize"} if cutoff else {"cognitive.think"}
        if (body["darwin_verified_draft_stop"] is not True or not binding.get(setting)
                or not body.get("verified_draft_completion") or phase not in phases
                or body.keys() & {"darwin_limit_reason", "darwin_argument_stop_at"}):
            raise ValueError("Darwin host completion requires a verified native edit and its original check")
        return
    if body.get("output_truncated") or cutoff:
        if (not cutoff or body.get("output_truncated") is not True
                or receipts.inflight is not None or body["response"] != latest["text"]
                or body.keys() & {"tool_stop", "darwin_host_handoff", "darwin_limit_reason",
                                  "verified_draft_completion"}):
            raise ValueError("Darwin output cutoff closure differs from its settled model phase")
        return
    if receipts.workflow_review_source_changed():
        if (not binding.get("workflow_reader") or (phase != "cognitive.think" and receipts.review_invalidation is None)
                or body.get("tool_stop") != WORKFLOW_REVIEW_REVISION_CHANGED
                or body.get("response") != WORKFLOW_REVIEW_REVISION_NOTICE
                or "darwin_limit_reason" in body or "darwin_host_handoff" in body):
            raise ValueError("Darwin revision stop requires a settled, approved workflow read")
        return
    if "darwin_argument_stop_at" in body:
        validate_darwin_argument_stop(receipts, body)
        return
    if "darwin_limit_reason" in body:
        reason = body["darwin_limit_reason"]
        if (not binding.get("continue_after_limit") or phase != "cognitive.finalize" or not valid_darwin_limit_reason(reason)
                or (reason == "tool_attempt_limit" and not _tool_limit_finalization(receipts, binding, phase))):
            raise ValueError("Darwin finalization reason differs from the settled phase")
    if "darwin_host_handoff" in body:
        calls = latest.get("calls", ())
        if (body["darwin_host_handoff"] is not True or not binding["descriptor"].get("allow_host_handoff")
                or not receipts.allows_draft_repair() or not body.get("draft_repair") or body["response"] != ""
                or receipts.inflight is not None or phase != "cognitive.think" or not calls
                or _remaining_tool_positions(receipts, binding) != 0
                or any(receipts.call_key(step, call["id"]) not in receipts.results for call in calls)):
            raise ValueError("Darwin handoff requires a settled tool limit and an admitted draft repair")
        return
    text = latest.get("text", "")
    if phase == "cognitive.think":
        marker = "Final Answer:"
        text = text[len(marker):].strip() if text.startswith(marker) else ""
    if body.get("read_evidence", {}).get("verified") and "finding_evidence" in body:
        text = receipts.assemble_finding_answer(text)
    if (
        receipts.inflight is not None or phase not in {"cognitive.think", "cognitive.finalize"}
        or latest.get("calls") or latest.get("darwin_reply", {}).get("proposal_rejection")
        or not text or body["response"] != text
    ):
        raise ValueError("Darwin worker closure requires its settled final answer")


def _proposal_rejection(status, issue, fallback, *, catalog=None, calls=()):
    from llmcore.agents.cognitive.hosted_replay import HOSTED_PROPOSAL_DIAGNOSTIC_LIMIT, HostedProposalRejection

    if valid_tool_proposal_issue(issue):
        detail = format_tool_proposal_issue(issue)
        if catalog and issue["code"] == "argument_schema" and "violations" not in issue:
            tool = calls[issue["call"] - 1]["name"]
            fields = sorted(catalog[tool].get("properties", {}))
            if fields:
                detail += f" Use the declared fields for `{tool}` ({', '.join(fields)})."
                issue = None
        if len(detail) <= HOSTED_PROPOSAL_DIAGNOSTIC_LIMIT and detail.isprintable():
            return HostedProposalRejection(status=status, detail=detail), issue
    return HostedProposalRejection(status=status, detail=fallback), None


async def _recorded_phase_usage(dispatcher, receipts, completion, reply):
    from wairu.sessions.turn_usage import capture_model_usage

    model_usage = capture_model_usage(reply)
    usage = receipts.usage_record(reply.usage, model_usage)
    priced = UsageRoute.observed(usage["adapter_provider"], usage["model"], usage["configured_instance"])
    prompt_count, completion_count = usage["prompt_tokens"], usage["completion_tokens"]
    fields = {
        "worker_usage": usage, "model_usage": model_usage,
        "worker_estimated_cost_usd": (
            estimate_route_cost(dispatcher._llmcore, priced, prompt_count, completion_count)
            if priced and prompt_count is not None and completion_count is not None else None
        ),
    }
    if receipts.worker.guarded:
        spend = dispatcher._recorded_spending(reply, completion["key"], receipts)
        await dispatcher._require_coding_settlement(spend, receipts)
        fields["spend"] = spend
    return fields


async def _complete_phase(dispatcher, receipts, request, attempt, phase_input, redirect_readers, reuse_readers, saved_reply,
                          *, check_sources=None):
    from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused
    from llmcore.agents.cognitive.hosted_replay import HostedProposalRejection
    from llmcore.agents.cognitive.hosted_tools import HostedToolModelReply
    from llmcore.context.recovery import ChatInputRejection, ContextRecovery
    from llmcore.exceptions import LLMCoreError, StreamCompletionUnconfirmed
    from llmcore.models import ToolCall
    from llmcore.routing.reservations import SpendError
    from llmcore.sessions import SessionInputPin

    from wairu.sessions.coding_archive import read_bound_saved_completion
    from wairu.sessions.managed_accounting import saved_reply_accounting_pending
    from wairu.sessions.recorded_provider import record_provider_outcomes
    from wairu.sessions.stream_idle import StreamIdleExpiry, attach_stream_idle_watchdog
    from wairu.sessions.tool_dispatch import _ToolProposalError, _accepts_kwarg, _validate_coding_group, extract_tool_calls

    client = dispatcher._llmcore
    route = receipts.worker.route
    completion = attempt["completion"]
    session = completion["session"]["session_id"]
    managed = receipts.managed_budget_route is not None
    pool = receipts.pool
    if pool:
        try:
            pool.require_current(client, dispatcher._spend_guard.output_limit)
        except ValueError as exc:
            raise UnsettledTurn("contract_changed", str(exc)) from exc
        route_options = {"pool": pool.name}
    else:
        dispatcher._require_worker_destination(route)
        route_options = route.request_options()
    if phase_input is not None:
        prompt, system, inputs = phase_input
        if await dispatcher._moderate_input(prompt):
            raise AdviceModelRefused("policy_blocked")
        schedule = dispatcher._request_schedule
        options = dispatcher.recorded_output_options(
            receipts.opened.get("max_output_tokens"), None if pool else route.instance or route.provider,
            None if pool else route.model,
            receipts.opened.get("response_token_reserve"),
        )
        spend_guard = dispatcher._spend_guard
        if spend_guard is not None:
            options["spend_guard"] = spend_guard
        if completion["stream"]:
            if attempt.get("capacity_queue"):
                schedule = receipts.schedule_provider_request(schedule, check_sources=check_sources)
            options.update(request_schedule=schedule, expected_destinations=route.destination_bindings())
            if (request.tools and receipts.worker.checkout is not None
                    and _accepts_kwarg(client.chat, "accept_truncated_tool_stream")):
                if spend_guard is None or (
                    pool is None and route.destination_revision is not None and route.supports_guarded_tool_cutoff(client)
                ):
                    options["accept_truncated_tool_stream"] = True
        elif check_sources is not None:
            await asyncio.to_thread(check_sources)
        input_limit = receipts.worker.engine.get("max_phase_input_tokens")
        if input_limit or receipts.worker.engine["descriptor"].get("retry_history_iterations"):
            rejection = receipts.darwin_context_rejection if attempt.get("darwin_context_retry") else None
            receipt_type = ChatInputRejection
            if rejection and rejection.get("request_not_sent") is True:
                from llmcore.context.recovery import LocalInputLimitRejection

                receipt_type = LocalInputLimitRejection
            options["context_recovery"] = ContextRecovery(
                retry_after=receipt_type(**rejection["rejection"]) if rejection else None,
                **({"max_input_tokens": input_limit} if input_limit else {}),
            )
        if pool is not None and receipts.worker.engine.get("pool_input_fallback") and not attempt.get("darwin_context_retry"):
            from wairu.sessions.pool_input import pool_input_recovery

            options["guarded_pool_input_recovery"] = pool_input_recovery(
                receipts, attempt, receipts.darwin_pool_input_refusals, input_limit, client=client,
            )
        with ExitStack() as trace:
            if recorder := dispatcher._recorder:
                trace.enter_context(recorder.bind_context_sequences(
                    None, None, model_start=(attempt["step"], attempt["sequence"]),
                ))
                trace.enter_context(recorder.attempt(
                    len(request.tools), len(inputs), 0, darwin_phase=request.operation.removeprefix("cognitive."),
                ))
            if managed:
                trace.enter_context(dispatcher._accounting_scope(
                    completion, attempt["step"], attempt["sequence"], source="dispatch",
                    defer=dispatcher._supports_deferred_accounting(),
                ))
            try:
                cutoff = receipts.cutoff
                async with record_provider_outcomes(
                    receipts, attempt["step"], attempt["sequence"],
                    on_stream_drain=cutoff.received if cutoff is not None else None,
                ):
                    observation = dispatcher._provider_trace_options(client.chat, {"tools": request.tools})
                    guard = (
                        attach_stream_idle_watchdog(
                            client.chat, observation, dispatcher._stream_idle_seconds, after_admission=True,
                        )
                        if completion["stream"] else None
                    )
                    async with guard.guarded() if guard is not None else nullcontext():
                        request_result = await client.chat(
                            prompt, system_message=system, extra_messages=inputs, session_id=session,
                            session_input_pin=SessionInputPin(**completion["session"]), completion_key=completion["key"],
                            tools=list(request.tools) or None, retain_tool_requests=managed or bool(request.tools),
                            enable_rag=False, stream=completion["stream"], **route_options, **options, **observation,
                            **({"observe_tool_results": tuple(attempt["observe_results"])}
                               if attempt.get("observe_results") else {}),
                        )
                        if completion["stream"]:
                            async with aclosing(request_result):
                                async for _ in request_result:
                                    pass
            except StreamIdleExpiry as exc:
                raise UnsettledTurn("provider_outcome_unknown", str(exc)) from exc
            except StreamCompletionUnconfirmed as exc:
                raise UnsettledTurn("provider_outcome_unknown", "The model stream ended without a verified reply") from exc
            except SpendError as exc:
                state = spend_guard.failure_status(exc) if spend_guard else "budget_unconfirmed"
                if managed and (pending := saved_reply_accounting_pending(exc)) is not None:
                    recovered = await dispatcher._lookup_saved_completion(receipts, initial_pending=pending, session_id=session)
                    if recovered:
                        saved_reply = recovered[1]
                        state = None
                if state == "budget_denied":
                    await asyncio.to_thread(receipts.note_budget_denied)
                    if waiting := await receipts.budget_wait_for(exc):
                        raise waiting from exc
                if state is not None:
                    raise AdviceModelRefused(state) from None
    reply = saved_reply if saved_reply is not None else await read_bound_saved_completion(client, completion, session)
    if reply is None:
        raise AdviceModelRefused("provider_outcome_unknown")
    if attempt.get("guarded_input"):
        try:
            history = (await client.get_session(session)).messages
        except LLMCoreError as exc:
            raise AdviceModelRefused("history_unavailable") from exc
        if (len(history) < 2 or history[-1].id != reply.assistant.id or history[-2].role != "user"
                or contract_digest({"prompt": history[-2].content}) != attempt["darwin_steered_prompt_sha256"]):
            raise AdviceModelRefused("worker_input_changed")
    if not pool:
        dispatcher._verify_worker_reply(route, reply.usage)
    if reply.stream_finish_reason == "length" or getattr(reply.usage, "finish_reason", None) == "length":
        if receipts.worker.checkout is None:
            raise AdviceModelRefused("output_limit")
        text = reply.assistant.content or ""
        if await dispatcher._moderate_model_output(text, []):
            raise AdviceModelRefused("policy_blocked")
        fields = await _recorded_phase_usage(dispatcher, receipts, completion, reply)
        fields["stream_finish_reason" if completion["stream"] else "buffered_finish_reason"] = "length"
        usage = fields["worker_usage"]
        return HostedToolModelReply(text, usage["prompt_tokens"] or 0, usage["completion_tokens"] or 0), fields, reply
    descriptor = receipts.worker.engine["descriptor"]
    repairable = bool(descriptor.get("max_proposal_repairs") and request.operation == "cognitive.think" and request.tools)
    rejection = issue = None
    provider_rejection = reply.assistant.metadata.get("llmcore_tool_proposal_rejection")
    try:
        if provider_rejection:
            raise ValueError("The provider reported an invalid proposal")
        calls = extract_tool_calls({"message": {"tool_calls": reply.assistant.tool_calls}}, strict=True)
    except ValueError:
        if not repairable:
            if provider_rejection:
                raise AdviceModelRefused("invalid_model_reply") from None
            raise
        calls = []
        rejection, issue = _proposal_rejection(
            "invalid_model_reply", reply.assistant.metadata.get("llmcore_tool_proposal_issue"),
            "Return complete native calls with JSON object arguments.",
        )
    if await dispatcher._moderate_model_output(reply.assistant.content, calls):
        raise AdviceModelRefused("policy_blocked")
    if calls and (repairable or (len(calls) > 1 and descriptor["native_calls_per_reply"] > 1)):
        catalog = {tool.name: tool.parameters for tool in request.tools}
        try:
            _validate_coding_group(calls, catalog, schema_limits=True, schema_fields=True)
        except ValueError as exc:
            if not repairable:
                raise AdviceModelRefused("invalid_tool_arguments") from None
            rejection, issue = _proposal_rejection(
                "invalid_tool_arguments", exc.issue if isinstance(exc, _ToolProposalError) else None,
                "Use the declared tool fields and their JSON types.",
                catalog=catalog, calls=calls,
            )
            calls = []
    inline = _inline_editors(receipts, receipts.worker.engine, attempt["step"], request.operation)
    if repairable and rejection is None and (
        detail := _reserved_edit_correction(receipts, request, attempt, calls, reply.assistant.content or "", inline=bool(inline))
    ):
        rejection = HostedProposalRejection(
            status=_RESERVED_EDIT_REJECTION, detail=detail,
            **({"allowed_tools": inline} if inline else {}),
        )
        calls = []
    fields = await _recorded_phase_usage(dispatcher, receipts, completion, reply)
    usage = fields["worker_usage"]
    if (repairable and not request.repair_of and redirect_readers and calls
            and len({call["id"] for call in calls}) == len(calls) <= descriptor["native_calls_per_reply"]
            and request.ordinal < receipts.worker.engine["max_model_attempts"]
            and sum("darwin_repair_of" in row for row in receipts.steps.values()) < descriptor["max_proposal_repairs"]):
        repeated = await asyncio.to_thread(
            find_read_redirect, receipts, attempt["step"], calls, redirect_readers,
            receipts.worker.engine["read_redirect"]["probe_bytes"],
        )
        if repeated:
            rejection = read_redirect_rejection(_redirect_detail(receipts.worker.engine))
            if rejection is None:
                raise AdviceModelRefused("engine_changed")
            fields["darwin_read_redirect"] = repeated
            calls = []
    if (descriptor["native_calls_per_reply"] == 1
            and len(calls) > 1 and (combined := combine_range_calls(calls))):
        if request.operation != "cognitive.think" or combined["name"] not in {tool.name for tool in request.tools}:
            raise AdviceModelRefused("unadmitted_tool_call")
        fields["darwin_read_group"] = calls
        calls = [combined]
    reuse = {}
    if reuse_readers and len(calls) <= descriptor["native_calls_per_reply"]:
        reuse = await asyncio.to_thread(
            find_mixed_read_reuse, receipts, attempt["step"], calls, reuse_readers,
            receipts.worker.engine["reuse_numbered_read_probe_bytes"],
            allow_full_batch=_allows_fully_reused_read_batch(receipts, receipts.worker.engine),
        )
    unreserved = _unreserved_tool_positions(receipts, receipts.worker.engine)
    if _exceeds_unreserved([call for call in calls if call["id"] not in reuse], unreserved):
        allowed_tools = (
            tuple(tool.name for tool in request.tools if tool.name in _WRITE_TOOLS)
            if _narrow_inspection_correction(receipts, receipts.worker.engine, unreserved, attempt) else ()
        )
        detail = _inspection_budget_message(unreserved)
        detail += (
            "Use the settled evidence and an attached edit tool."
            if allowed_tools else "Use the settled evidence to propose the next edit or select a smaller inspection."
        )
        rejection = HostedProposalRejection(
            status="tool_attempt_limit", detail=detail,
            **({"allowed_tools": allowed_tools} if allowed_tools else {}),
        )
        issue = None
        fields.pop("darwin_read_group", None)
        calls = []
        reuse = {}
    if issue is not None:
        fields["darwin_proposal_issue"] = issue
    if reuse:
        fields["darwin_reused_reads"] = reuse
    return HostedToolModelReply(
        reply.assistant.content if rejection is None else "", usage["prompt_tokens"] or 0, usage["completion_tokens"] or 0,
        tuple(ToolCall.model_validate(call) for call in calls),
        **({"proposal_rejection": rejection} if rejection is not None else {}),
        **({"reused_call_ids": tuple(reuse)} if reuse else {}),
    ), fields, reply


async def run_darwin_worker(dispatcher, receipts):
    """Run admitted phases through a host-owned transport and recorded tools."""
    if not _supports_darwin_workers(dispatcher._llmcore):
        raise UnsettledTurn("engine_changed", "The installed llmcore lacks the worker's hosted tool replay capability")

    from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused
    from llmcore.agents.cognitive.hosted_replay import HostedPhaseReceipt, HostedProposalRejection, HostedReplay
    from llmcore.agents.cognitive.hosted_tools import HostedToolDeferred
    from llmcore.context.recovery import ContextRequestRejected, ContextRetryRefused
    from llmcore.exceptions import LLMCoreError, RequiredContextOverflow
    from llmcore.models import ToolResult
    from llmcore.usage import ChatUsage

    from wairu.sessions.coding_archive import storage_binding
    from wairu.sessions.swarm_reads import verify_worktree_feedback
    from wairu.sessions.tool_dispatch import (
        ToolTurnResult,
        _is_builtin_file_reader,
        _is_builtin_range_reader,
        convert_tools_to_llmcore,
        format_tool_result_content,
    )

    worker = receipts.worker
    binding = read_darwin_binding(worker.engine)
    route = worker.route
    if (
        not pinned_route(route) or not route.destination_bindings() or worker.compaction
        or (isinstance(route, CodingPool) and (not worker.guarded or receipts.pool != route))
    ):
        raise UnsettledTurn("contract_changed", "Darwin requires a pinned route and recorded model phases")
    workflow_reader = binding.get("workflow_reader")
    observe_reads = workflow_reader or binding.get("observe_source_reads")
    if workflow_reader:
        if worker.checkout or not worker.workflow_review_file or not worker.guarded or isinstance(route, CodingPool):
            raise UnsettledTurn("contract_changed", "Darwin requires its approved workflow file scope")
    elif not worker.checkout:
        raise UnsettledTurn("contract_changed", "Darwin requires its approved worktree")
    if worker.guarded:
        guard = dispatcher._spend_guard
        if (guard is None or guard.budget != worker.budget
                or guard.owner != worker.owner(worker.generation) or dispatcher._request_schedule is None):
            raise UnsettledTurn("contract_changed", "Darwin requires its admitted shared budget and guarded stream")
    descriptor = binding["descriptor"]
    input_limit = binding.get("max_phase_input_tokens")
    retry_enabled = descriptor.get("retry_history_iterations")
    if binding.get("pool_input_fallback"):
        client = dispatcher._llmcore
        if (receipts.pool is None or not getattr(client, "supports_guarded_pool_input_recovery", False)
                or binding["pool_input_fallback"] != contract_digest(client.routing.settings())):
            raise UnsettledTurn("contract_changed", "The admitted Darwin pool input fallback is unavailable or changed")
    if retry_enabled or input_limit:
        from wairu.sessions.reactive_compaction import require_worker_context_recovery

        require_worker_context_recovery(
            dispatcher._llmcore, receipts, stream=dispatcher._request_schedule is not None,
        )
        if input_limit:
            from llmcore.context.recovery import ContextRecovery

            if not hasattr(ContextRecovery, "max_input_tokens"):
                raise UnsettledTurn("engine_changed", "The installed llmcore cannot restore Darwin input limits")
    if binding.get("read_redirect") and read_redirect_rejection(_redirect_detail(binding)) is None:
        raise UnsettledTurn("engine_changed", "The installed llmcore cannot reopen redirected Darwin reads")
    if binding.get("narrow_edit_corrections") and "allowed_tools" not in HostedProposalRejection.model_fields:
        raise UnsettledTurn("engine_changed", "The installed llmcore cannot reopen narrowed Darwin corrections")
    scope_limit = receipts.opened.get("darwin_limit_edit_focus")
    scope_edits = scope_limit or binding.get("scope_reserved_edit_decisions")
    if scope_edits and not _supports_reserved_edit_scope():
        raise UnsettledTurn("engine_changed", "The installed llmcore cannot reopen scoped Darwin edit decisions")
    try:
        if any(binding.get(key) for key in (
            "correct_reserved_edit_proposals", "correct_argument_continuation", "correct_inline_edit_proposals",
        )):
            _require_reserved_edit_rejection()
        policy = require_darwin_descriptor(dispatcher._llmcore, binding)
    except ValueError as exc:
        raise UnsettledTurn("engine_changed", str(exc)) from exc
    if binding.get("observe_source_reads"):
        client = dispatcher._llmcore
        supports = getattr(client, "can_observe_scheduled_stream_results", None)
        if (dispatcher._request_schedule is None
                or (not worker.guarded and (not callable(supports) or supports(route.target) is not True))):
            raise UnsettledTurn("engine_changed", "The admitted Darwin route cannot confirm native read delivery")

    entries = dispatcher._aggregate_tools(local_only=True)
    if workflow_reader:
        from wairu.plugins.builtin.subagents import _ReviewFile

        if len(entries) != 1:
            raise UnsettledTurn("tool_denied", "Darwin workflow reviews require a single numbered reader")
        [(definition, source)] = entries
        scope = getattr(getattr(definition.handler, "__self__", None), "worker_checkout", None)
        expected = worker.workflow_review_file
        if (source is not None or definition.name != "read_file_lines"
                or not _is_builtin_file_reader(definition) or definition.requires_approval
                or not isinstance(scope, _ReviewFile)
                or str(scope.path) != expected["path"] or scope.read_revision != expected["revision"]
                or scope.git_source != expected.get("git")):
            raise UnsettledTurn("tool_denied", "The approved Darwin review reader or file revision changed")
    active_tools = _TOOLS
    read_archive = None
    if binding.get("recall_source_reads"):
        read_archive = dispatcher._saved_text_reader(receipts, entries, archive=READ_WORKER_HISTORY)
        if read_archive is not None:
            entries.append((read_archive.definition(), None))
            active_tools |= {READ_WORKER_HISTORY}
    tools = convert_tools_to_llmcore([
        td for td, _ in entries if td.name in active_tools and dispatcher._is_tool_allowed(td.name)
    ])
    names = {tool.name for tool in tools}
    argument_editor = (receipts.opened.get("darwin_argument_editor") or {}).get("tool")
    if argument_editor and argument_editor not in names:
        raise UnsettledTurn("tool_denied", "The editor in the saved Darwin argument correction is unavailable")
    if (scope_limit or (scope_edits and binding.get("apply_edit_tool_reserve"))) and not names & _WRITE_TOOLS:
        raise UnsettledTurn("tool_denied", "The required Darwin edit has no authorized editor")
    hooks = dispatcher._hooks
    live_sources = None
    if limits := binding.get(LIVE_SOURCE_LIMITS):
        live_readers = (
            td for td, source in entries if source is None and td.name in names
            and not (hooks and (hooks.has_pre_tool or hooks.has_post_tool))
        )
        live_sources = WorktreeHistorySources(receipts, limits, live_readers)
    redirect_readers = {}
    reuse_readers = {}
    correction_readers = {}
    correction_policy = binding.get("edit_correction_evidence") or {}
    bounded_correction = bool(correction_policy.get("max_paths"))
    if (binding.get("read_redirect") or binding.get("reuse_numbered_read_probe_bytes") or bounded_correction) and not (
        hooks and (hooks.has_pre_tool or hooks.has_post_tool)
    ):
        readers = {
            td.name: td.handler.__self__ for td, source in entries
            if source is None and td.name in names and not td.requires_approval and td.execution_target != "remote"
            and (_is_builtin_file_reader(td) or _is_builtin_range_reader(td))
        }
        if binding.get("read_redirect"):
            redirect_readers = {name: reader.allowed_dirs for name, reader in readers.items()}
        if binding.get("reuse_numbered_read_probe_bytes") or bounded_correction:
            trusted = {
                name: reader for name, reader in readers.items()
                if (dispatcher._focused_edit_reader if name == "read_file_lines" else
                    dispatcher._focused_patch_range_reader)(entries, receipts)
            }
            if binding.get("reuse_numbered_read_probe_bytes"):
                reuse_readers = trusted
            if bounded_correction:
                correction_readers = {name: reader.allowed_dirs for name, reader in trusted.items()}
    prior = tuple(
        HostedPhaseReceipt.model_validate_json(json.dumps(row["darwin_reply"], allow_nan=False))
        for row in receipts.steps.values()
    )
    worktree_step = len(prior) - 1
    worktree_prefix = receipts.darwin_worktree_recovery_prefix(worktree_step, require_latest=False)
    executed = []
    phase_usage = {}
    completed_phase = None
    await dispatcher.restore_worker_usage(receipts)

    async def check_host_completion(step, *, after_cutoff=False):
        setting = "finish_after_verified_cutoff" if after_cutoff else "finish_after_verified_draft"
        if not binding.get(setting) or not step or receipts.inflight is not None:
            return None
        if worker.steering and (await asyncio.to_thread(receipts.steering_input, step))[0]:
            return None
        from wairu.sessions.swarm_draft_checks import verified_draft_stop

        try:
            return await asyncio.to_thread(verified_draft_stop, receipts, confirm_checkout=True)
        except (OSError, sqlite3.Error, ValueError):
            return None

    def verified_draft_result(proof, tools_executed):
        from wairu.sessions.swarm_draft_checks import verified_draft_stop_response

        return ToolTurnResult(response_text=verified_draft_stop_response(proof), tools_executed=tools_executed,
                              verified_draft_completion=proof, darwin_verified_draft_stop=True)

    async def output_cutoff_result():
        latest = receipts.steps.get(len(receipts.steps) - 1, {})
        if output_limited_answer(latest):
            tools_executed = receipts.executed_tool_results()
            if proof := await check_host_completion(len(receipts.steps), after_cutoff=True):
                return verified_draft_result(proof, tools_executed)
            return ToolTurnResult(response_text=latest["text"], tools_executed=tools_executed, output_truncated=True)
        return None

    if recorded_cutoff := await output_cutoff_result():
        return recorded_cutoff

    recovered_phase = False
    local_failure = None
    budget_wait = None
    handoff_repair = None
    host_completion = None

    def worktree_results(calls):
        return [receipts.results[receipts.call_key(worktree_step, call["id"])]["result"] for call in calls]

    async def request_handoff(limit):
        nonlocal handoff_repair
        if not receipts.allows_draft_repair() or receipts.inflight is not None:
            return False
        from wairu.sessions.swarm_draft_checks import draft_repair_for_turn

        latest = receipts.steps[len(receipts.steps) - 1]
        if (latest["darwin_input"]["request_id"] != limit.model_request_id
                or tuple(call["id"] for call in latest["calls"]) != limit.effect_ids):
            raise ValueError("The hosted handoff differs from the last settled native proposal")
        handoff_repair = await asyncio.to_thread(draft_repair_for_turn, receipts)
        return handoff_repair is not None

    def select_tool_names(ordinal, _, offered):
        if editor := _argument_editor_at(receipts, ordinal - 1, "cognitive.think"):
            return tuple(name for name in offered if name == editor)
        if _reserved_edit_decision(receipts, binding, ordinal - 1, "cognitive.think"):
            return tuple(name for name in offered if name in _WRITE_TOOLS)
        return offered

    async def dispatch_phase(request):
        nonlocal budget_wait, completed_phase, phase_usage, recovered_phase, local_failure, host_completion
        if workflow_reader and receipts.workflow_review_source_changed():
            raise AdviceModelRefused(WORKFLOW_REVIEW_REVISION_CHANGED)
        step = request.ordinal - 1
        if host_completion := await check_host_completion(step):
            raise AdviceModelRefused("verified_draft_complete")
        if worktree_prefix is not None and step == worktree_step + 1:
            calls = receipts.steps[worktree_step]["calls"]
            try:
                await asyncio.to_thread(
                    verify_worktree_feedback, worker.checkout, calls, worktree_results(calls),
                    ordered=True, strict_read_revisions=True,
                )
            except UnsettledTurn as exc:
                local_failure = exc
                raise AdviceModelRefused(exc.state) from None
        rejection = receipts.darwin_context_rejection
        if rejection and not rejection["retry_history"]:
            raise AdviceModelRefused("context_recovery_stopped")
        identity = phase_identity(request)
        inline = _inline_editors(receipts, binding, step, request.operation)
        if inline and {tool.name for tool in request.tools} != set(inline):
            raise AdviceModelRefused("engine_changed")
        scoped = bool(inline) or _reserved_edit_decision(receipts, binding, step, request.operation)
        budget = _decision_budget(receipts, binding, request.operation)
        if budget is not None:
            allowance = getattr(request, "budget", None)
            if allowance is None or asdict(allowance) != budget:
                raise AdviceModelRefused("engine_changed")
        attempt = receipts.provider_attempt
        phase_input = None
        saved_reply = None
        if receipts.inflight is not None:
            if receipts.inflight != step or attempt["darwin_input"] != identity:
                raise AdviceModelRefused("replay_changed")
            try:
                completion = attempt["completion"]
                recovered = await dispatcher._lookup_saved_completion(receipts, session_id=completion["session"]["session_id"])
                if recovered:
                    saved_reply = recovered[1]
            except UnsettledTurn as exc:
                raise AdviceModelRefused(exc.state) from None
            if saved_reply is None:
                await receipts.retry_darwin_phase()
                if receipts.inflight is not None:
                    raise AdviceModelRefused("provider_outcome_unknown")
        recovering = receipts.inflight is not None
        if not recovering:
            if (_argument_editor_at(receipts, step, request.operation)
                    and not await asyncio.to_thread(worker.checkout.matches_required_edit_baseline)):
                raise AdviceModelRefused("history_changed")
            retry = receipts.pending_provider_retry
            if retry and (retry["step"] != step or attempt["darwin_input"] != identity):
                raise AdviceModelRefused("replay_changed")
            if workflow_reader:
                try:
                    current = await receipts.verify_workflow_review_before_dispatch()
                except UnsettledTurn as exc:
                    raise AdviceModelRefused(exc.state) from None
                if not current:
                    raise AdviceModelRefused(WORKFLOW_REVIEW_REVISION_CHANGED)
            context_retry = attempt.get("darwin_context_retry") if retry else None
            if retry and retry.get("source") == "darwin_context":
                context_retry = rejection["sequence"]
            if dispatcher._worker_spend is not None:
                try:
                    dispatcher._worker_spend.require_next_request()
                except WorkerSpendStopped as exc:
                    raise AdviceModelRefused(str(exc).partition(":")[0]) from None
            client = dispatcher._llmcore
            session = darwin_phase_session(receipts.id, step)
            pin = asdict(await client.get_session_input_pin(session))
            completion = {
                "key": _phase_completion_key(session, retry, worker.guarded), "session": pin, "store": storage_binding(client),
                "runtime": contract_digest(route.record()), "stream": dispatcher._request_schedule is not None,
                **({"spend": True} if worker.guarded else {}),
            }
            evidence = post_edit_evidence(
                receipts, step, request.operation, binding.get("post_edit_evidence"),
            )
            revisions = await asyncio.to_thread(
                revision_context, receipts, step, request.operation, binding.get("revision_context"),
            )
            redirected = await asyncio.to_thread(_redirect_context, receipts, step)
            edit_page = None
            if bounded_correction:
                if retry:
                    if record := attempt.get("darwin_edit_correction_source"):
                        try:
                            edit_page = await asyncio.to_thread(
                                restore_edit_correction_windows, receipts, step, correction_policy, record,
                                scoped=scoped, readers=correction_readers,
                            )
                        except ValueError as exc:
                            local_failure = UnsettledTurn(WORKER_RETRY_SOURCE_CHANGED, str(exc))
                            raise AdviceModelRefused(local_failure.state) from None
                elif correction_readers:
                    edit_page = await asyncio.to_thread(
                        edit_correction_windows, receipts, step, correction_policy, correction_readers, scoped=scoped,
                    )
            elif correction_policy and not (hooks and (hooks.has_pre_tool or hooks.has_post_tool)):
                edit_page = await asyncio.to_thread(
                    edit_correction_page, receipts, step, correction_policy,
                    verify_now=True, scoped=scoped,
                )
            unreserved = _unreserved_tool_positions(receipts, binding) if request.tools else None
            pending_edits = pending_reserved_edit_paths(receipts) if request.tools else None
            available = None
            if binding.get("show_spend_availability"):
                if retry:
                    available = attempt["darwin_spend_available"]
                else:
                    balance = await asyncio.to_thread(guard.ledger.status, guard.budget)
                    available = balance["available"]
            original = _phase_input(request, evidence, revisions, binding, redirected, budget, unreserved, edit_page,
                                    available=available, pending_edits=pending_edits,
                                    reused_read_batch=bool(request.tools and _previous_read_batch_reused(receipts, step)),
                                    reduced_history=context_retry is not None)
            reads = []
            if observe_reads:
                try:
                    retained_reads = attempt["observe_results"] if retry else None
                    if context_retry is not None:
                        retained_reads = rejection.get(_RETRY_READ_FEEDBACK, retained_reads)
                    original, reads = await asyncio.to_thread(
                        _native_read_inputs, receipts, step, original, retained_reads,
                    )
                except UnsettledTurn as exc:
                    raise AdviceModelRefused(exc.state) from None
            repair_of = getattr(request, "repair_of", None)
            while True:
                phase_input = original
                admission = {}
                if binding.get("phase_steering") and worker.steering:
                    prompt, system, inputs = original
                    input_binding, prompt, guidance = await dispatcher._assemble_worker_input(receipts, step, prompt)
                    admission["guarded_input"] = input_binding
                    if input_binding:
                        phase_input = prompt, "\n\n".join([system, *guidance]), inputs
                        admission["darwin_steered_prompt_sha256"] = contract_digest({"prompt": prompt})
                prompt, system, _ = phase_input
                admission["darwin_dispatch_sha256"] = contract_digest({"prompt": prompt, "system": system})
                if completion["stream"]:
                    admission["capacity_queue"] = True
                if retry:
                    admission["owner_retry_sequence"] = retry["sequence"]
                if context_retry is not None:
                    admission["darwin_context_retry"] = context_retry
                if retry and live_sources is not None and binding.get(VERIFY_RETRY_SOURCES):
                    try:
                        await asyncio.to_thread(
                            require_current_worktree_sample, live_sources.changed_retry_source,
                            step, attempt[LIVE_SOURCE_RECEIPT],
                        )
                    except UnsettledTurn as exc:
                        local_failure = exc
                        raise AdviceModelRefused(exc.state) from None
                try:
                    await receipts.add(
                        "attempt.started", f"{step}-after-{retry['sequence']}" if retry else str(step),
                        step=step, darwin_input=identity, completion=completion,
                        darwin_context=_phase_context(phase_input, request.tools),
                        **({LIVE_SOURCE_RECEIPT: live_sources.revisions(step)} if live_sources is not None else {}),
                        **({"observe_results": reads} if observe_reads else {}),
                        **({"darwin_repair_of": repair_of} if repair_of is not None else {}),
                        **({"darwin_edit_evidence": evidence} if evidence else {}),
                        **({"darwin_revision_context": revisions} if revisions else {}),
                        **({"darwin_edit_correction_source": _edit_correction_record(edit_page)} if edit_page else {}),
                        **({"darwin_reserved_edit_tools": [tool.name for tool in request.tools]} if scoped else {}),
                        **({"darwin_tool_limit": True} if _tool_limit_finalization(receipts, binding, request.operation) else {}),
                        **({"darwin_budget": budget} if budget is not None else {}),
                        **({"darwin_spend_available": available} if available is not None else {}),
                        **({"darwin_redirect_context": _redirect_record(redirected)} if redirected else {}),
                        **admission,
                    )
                except (SteeringAdvanced, QueuedInstructionWithdrawn):
                    continue
                except UnsettledTurn as exc:
                    local_failure = exc
                    raise AdviceModelRefused(exc.state) from None
                break
            attempt = receipts.provider_attempt
        check_sources = None
        if (phase_input is not None and live_sources is not None and binding.get(VERIFY_RETRY_SOURCES)
                and (source_sample := attempt.get(LIVE_SOURCE_RECEIPT))):
            check_sources = partial(require_current_worktree_sample, live_sources.changed_retry_source, step, source_sample)
        try:
            reply, phase_usage, completed_phase = await _complete_phase(
                dispatcher, receipts, request, attempt, phase_input, redirect_readers, reuse_readers, saved_reply,
                check_sources=check_sources,
            )
        except UnsettledTurn as exc:
            if exc.state == WORKER_BUDGET_WAIT:
                budget_wait = exc
            if exc.state == WORKER_RETRY_SOURCE_CHANGED:
                local_failure = exc
            raise AdviceModelRefused(exc.state) from None
        except (ContextRequestRejected, RequiredContextOverflow) as exc:
            preparation = isinstance(exc, RequiredContextOverflow)
            proof = getattr(exc, "receipt", None)
            if proof is None:
                raise
            if exc.request_not_sent:
                from llmcore.context.recovery import LocalInputLimitRejection

                if not input_limit or not (preparation or isinstance(proof, LocalInputLimitRejection)):
                    raise AdviceModelRefused("context_recovery_stopped") from None
            if not (retry_enabled or input_limit):
                raise AdviceModelRefused("context_recovery_stopped") from None
            can_retry = not preparation and bool(retry_enabled and request.reduced_history_prompt) and rejection is None
            native_reads = {}
            if can_retry and binding.get(RETRY_OMIT_CONFIRMED_READS):
                original_reads = attempt.get("observe_results", [])
                retained_reads = await asyncio.to_thread(_retry_read_feedback, receipts, step, request, original_reads)
                if retained_reads != original_reads:
                    native_reads[_RETRY_READ_FEEDBACK] = retained_reads
            saved_refusal = receipts.darwin_pool_input_refusals.get((proof.instance, proof.model))
            recorded = record_context_rejection(proof)
            await receipts.add(
                "attempt.context_rejected", str(attempt["sequence"]), step=step, attempt_sequence=attempt["sequence"],
                rejection=recorded, retry_history=can_retry,
                **native_reads,
                **({"request_not_sent": True} if exc.request_not_sent else {}),
                **({"pool_refusal_sequence": saved_refusal["sequence"]}
                   if exc.request_not_sent and saved_refusal and saved_refusal["rejection"] == recorded else {}),
            )
            if not can_retry:
                raise AdviceModelRefused("context_recovery_stopped") from None
            return None
        except ContextRetryRefused:
            if attempt.get("darwin_context_retry"):
                await receipts.add(
                    "context.retry.stopped", str(attempt["sequence"]), step=step, attempt_sequence=attempt["sequence"],
                    not_sent=True, code="retry_refused", reason="The shortened Darwin request was refused before dispatch.",
                )
            raise AdviceModelRefused("context_recovery_stopped") from None
        except LLMCoreError as exc:
            from wairu.sessions.provider_failure import format_provider_failure, provider_failure_metadata

            if refusal := worker_dispatch_refusal(exc):
                local_failure = refusal
                raise AdviceModelRefused(refusal.state) from None
            if not (failure := provider_failure_metadata(exc)):
                raise
            local_failure = UnsettledTurn("host_dispatch_failed", format_provider_failure(failure))
            raise AdviceModelRefused(local_failure.state) from None
        recovered_phase = recovering
        return reply

    async def dispatch(request):
        reply = await dispatch_phase(request)
        if reply is None:
            reply = await dispatch_phase(request)
        if output_limited_answer(phase_usage):
            await save(HostedPhaseReceipt(**phase_identity(request), text=reply.text,
                                          prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens))
            raise AdviceModelRefused("output_limit")
        return reply

    async def save(phase):
        step = len(receipts.steps)
        start = receipts.provider_attempt
        reject_field = {"proposal_rejection"} if getattr(phase, "proposal_rejection", None) is None else None

        def confirm_phase(db):
            if "spend" in phase_usage:
                receipts.check_spend(dispatcher._spend_guard.ledger, phase_usage["spend"], db=db)
            receipts._confirm_input(db, start, None)
            if observed := start.get("observe_results"):
                from wairu.sessions.swarm_reads import confirm_recorded_reads

                confirm_recorded_reads(
                    db, worker, observed, completed_phase, phase_usage.get("spend", {}).get("attempt"), (),
                    request_generation=start["worker_generation"], recovered=recovered_phase,
                )

        await receipts.add(
            "attempt.settled", str(step), step=step, darwin_input=phase_identity(phase),
            darwin_reply=phase.model_dump(mode="json", exclude=reject_field),
            attempt_sequence=start["sequence"],
            text=phase.text, calls=phase_calls(receipts, step, phase.tool_calls),
            before_insert=confirm_phase if start.get("guarded_input") or worker.guarded or start.get("observe_results") else None,
            **({"darwin_repair_of": start["darwin_repair_of"]} if "darwin_repair_of" in start else {}),
            **({"darwin_provider_recovered": True} if recovered_phase else {}),
            **{key: value for key, value in phase_usage.items()
               if key != "darwin_reused_reads" or getattr(phase, "reused_call_ids", ())},
        )
        dispatcher._record_usage(
            ChatUsage(**phase_usage["worker_usage"]), sample=phase_usage["model_usage"],
            estimated_cost=phase_usage["worker_estimated_cost_usd"], trace_usage=not recovered_phase,
            **({"source": "ledger"} if worker.guarded else {}),
        )

    def matches_request(request):
        step = int(request.model_request_id.rsplit("/", 1)[1]) - 1
        saved = receipts.steps[step]
        proposals = saved["calls"]
        for native, proposal in zip(saved["darwin_reply"]["tool_calls"], proposals, strict=True):
            if (request.call.model_dump(mode="json") == proposal and native["id"] == request.provider_call_id
                    and saved["darwin_input"]["request_id"] == request.model_request_id):
                return step, proposal
        raise HostedToolDeferred("effect_unconfirmed")

    def feedback(step, call, result, *, batch=False):
        # The journal restores object keys in canonical order.
        ordered = json.loads(json.dumps(result, sort_keys=True, allow_nan=False))
        if _observed_numbered_result(binding, result):
            content = f"Saved numbered source lines · wairu-read:{_read_message_id(receipts, step, call['id'])}"
        else:
            content = format_tool_result_content(ordered, include_error_code=True)
        is_error = not tool_outcome_ok(call["name"], result) if batch else result.get("success") is not True
        revision_changed = tool_error_summary(result).get("error_code") == WORKFLOW_REVIEW_REVISION_CHANGED
        return ToolResult(tool_call_id=call["id"], content=content, is_error=is_error or revision_changed)

    async def checked_feedback(step, calls, results):
        nonlocal local_failure
        from wairu.sessions.swarm_draft_checks import with_draft_check

        historical = step + 1 < len(receipts.steps) or receipts.inflight is not None
        try:
            return await asyncio.to_thread(with_draft_check, receipts, step, calls, results, historical=historical)
        except StopBeforeDispatch:
            raise asyncio.CancelledError(MEMBER_STOP) from None
        except UnsettledTurn as exc:
            local_failure = exc
            raise HostedToolDeferred("effect_unconfirmed") from None

    checked = binding.get("draft_check_feedback") == DRAFT_CHECK_FEEDBACK

    async def effect(request):
        nonlocal local_failure
        step, proposal = matches_request(request)
        proposals = receipts.steps[step]["calls"]
        batched = len(proposals) > 1
        if batched and _batch_blocker(receipts, step, proposal["id"]) is not None:
            raise HostedToolDeferred("effect_unconfirmed")
        await asyncio.to_thread(worker.check_worktree_input)
        if proposal["name"] == READ_WORKER_HISTORY:
            saved = receipts.results.get(receipts.call_key(step, proposal["id"]), {}).get("result")
            if saved and saved["success"]:
                try:
                    if (read_archive is None
                            or await read_archive.read_before(step, **proposal["arguments"]) != saved["result"]):
                        raise ValueError("The archived source scope changed")
                except (OSError, ValueError) as exc:
                    local_failure = UnsettledTurn("worker_source_changed", str(exc))
                    raise HostedToolDeferred("effect_unconfirmed") from None
        recovering_worktree = worktree_prefix is not None and step == worktree_step
        if recovering_worktree and worktree_prefix < len(proposals) and proposal == proposals[worktree_prefix]:
            try:
                await asyncio.to_thread(
                    dispatcher._verify_worktree_remainder, receipts, step, proposals[:worktree_prefix + 1],
                    worktree_results(proposals[:worktree_prefix]), worktree_prefix, entries, names,
                )
            except UnsettledTurn as exc:
                local_failure = exc
                raise HostedToolDeferred("effect_unconfirmed") from None
        key = receipts.call_key(step, proposal["id"])
        reconciling_write = (
            recovering_worktree and proposal["name"] in _WRITE_TOOLS
            and key in receipts.effects and key not in receipts.results
        )
        try:
            result = await dispatcher._recorded_call(
                receipts, step, proposal, entries,
                await dispatcher._moderate_model_output(receipts.steps[step]["text"], [proposal]), advertised_names=names,
                tools_executed=executed, pending_approvals=[],
            )
            if reconciling_write and (not tool_outcome_ok(proposal["name"], result)
                                      or (proposal["name"] == PATCH_FILES and result["result"]["status"] != "applied")):
                raise UnsettledTurn("outcome_unknown", "The admitted worktree patch did not publish all approved file images")
        except UnsettledTurn as exc:
            if not recovering_worktree and exc.state != "draft_check_changed":
                raise
            local_failure = exc
            raise HostedToolDeferred("effect_unconfirmed") from None
        if checked and not batched:
            [result] = await checked_feedback(step, proposals, [result])
        return feedback(step, proposal, result, batch=batched)

    async def record_skipped(request, blocker):
        step, proposal = matches_request(request)
        result = skipped_batch_result(proposal, blocker)
        if saved := receipts.results.get(receipts.call_key(step, proposal["id"])):
            if saved != {"step": step, **result}:
                raise ValueError("A recovered skipped call differs from its blocked batch position")
        else:
            validate_batch_event(receipts, "tool.result", {"step": step, **result})
            await receipts.add_call("tool.result", step, proposal["id"], **result)

    async def reuse_effect(request):
        nonlocal local_failure
        step, call = matches_request(request)
        key = receipts.call_key(step, call["id"])
        references = _read_reuse(receipts, step, call)
        if references is None or _batch_blocker(receipts, step, call["id"]) is not None:
            raise HostedToolDeferred("effect_unconfirmed")
        try:
            await asyncio.to_thread(worker.check_worktree_input)
        except WorkerCheckoutChanged as exc:
            local_failure = UnsettledTurn("worker_source_changed", str(exc))
            raise HostedToolDeferred("effect_unconfirmed") from None
        saved = receipts.results.get(key)
        if saved is None:
            pages = reused_numbered_pages(receipts, step, call, references)
            current = await asyncio.to_thread(
                reused_pages_current, receipts, call, pages, reuse_readers.get(call["name"]),
                binding["reuse_numbered_read_probe_bytes"],
            )
            saved = reused_read_result(call, pages, references, current=current)
            await receipts.add_call("tool.result", step, call["id"], **saved)
        return feedback(step, call, saved["result"], batch=True)

    async def finish_batch(requests, outcomes):
        step, _ = matches_request(requests[0])
        proposals = receipts.steps[step]["calls"]
        sources = [receipts.results[receipts.call_key(step, proposal["id"])]["result"] for proposal in proposals]
        results = await checked_feedback(step, proposals, sources)
        return tuple(
            feedback(step, proposal, result, batch=True) if outcome is not None else None
            for proposal, result, outcome in zip(proposals, results, outcomes, strict=True)
        )

    def retry_rejected_tool(request):
        step, proposal = matches_request(request)
        return unapplied_anchor_rejection(receipts, step, proposal)

    recovered_positions = {}
    if retries := binding.get("anchor_repair_retries"):
        recovered_positions = {"max_rejected_tool_retries": retries, "retry_rejected_tool": retry_rejected_tool}
        if binding.get("direct_anchor_repair"):
            recovered_positions["direct_rejected_tool_retry"] = True
    replay = HostedReplay(save, prior, effect, **recovered_positions)
    if descriptor["native_calls_per_reply"] > 1:
        replay = HostedReplay(
            save, prior, effect, record_skipped=record_skipped, finish_batch=finish_batch if checked else None,
            **recovered_positions,
            **({"reuse_effect": reuse_effect} if binding.get("reuse_numbered_read_probe_bytes") else {}),
        )

    question, context = receipts.opened["prompt"], receipts.opened["system_prompt"]
    if argument_editor:
        schema = next(tool.parameters for tool in tools if tool.name == argument_editor)
        hint = format_tool_argument_contract(schema)
        question += (f"\n\nYour first decision is to correct the rejected `{argument_editor}` call. "
                     "Use the saved numbered source and its exact revision for the authorized edit. "
                     "After the edit, use the recorded verifier result to report the outcome.")
        if hint:
            question += f" {hint}"
    archives = []
    if (history_policy := binding.get("turn_history")) and receipts.iteration:
        from wairu.sessions.swarm_darwin_archive import darwin_turn_history

        max_turns = history_policy.get("max_turns", 1)
        try:
            question, history, numbered_read = await asyncio.to_thread(
                darwin_turn_history, worker, receipts.iteration, question, history_policy["max_bytes"],
                max_turns=max_turns, source_revisions=receipts.opened.get(OPENING_SOURCE_REVISIONS),
                exact_numbered=receipts.opened.get(ARCHIVE_SOURCE_REFRESH) is True,
            )
        except ValueError as exc:
            raise UnsettledTurn("history_changed", str(exc)) from exc
        if scope_limit and not numbered_read:
            raise UnsettledTurn("history_changed", "Darwin continuation no longer has its admitted numbered source")
        question += "\n\n" + history_policy["guidance"]["text"]
        if history:
            source = "preceding Darwin turn" if min(max_turns, receipts.iteration) == 1 else "recent Darwin turns"
            archive = f"\n\nSettled evidence from the {source}:\n" + history
            archives.append(archive)
            question += archive
    elif binding.get("preserve_original_assignment") and receipts.iteration:
        from wairu.sessions.swarm_darwin_archive import darwin_assignment

        try:
            question = await asyncio.to_thread(darwin_assignment, worker, question)
        except ValueError as exc:
            raise UnsettledTurn("history_changed", str(exc)) from exc
    if history := binding.get("follow_history"):
        if "guidance" in history:
            archive = "\n\nHistorical evidence from the previous assignment:\n" + history["text"]
            context += archive
        else:
            archive = "\n\nVerified public history from the previous assignment:\n" + history["text"]
            question += archive
        archives.append(archive)
    if live_sources is not None:
        live_sources.attach_archives(archives)
        await live_sources.prepare_opening()
    provider, model = ("pool", route.name) if isinstance(route, CodingPool) else (route.instance or route.provider, route.model)
    project_result, project_context = _history_source_projectors(receipts, archives, live_sources)
    project_results = policy.pop("project_history_results", False)
    project_archives = policy.pop("project_history_context", False)
    policy.pop("prepare_history_results", None)
    result = await dispatcher._llmcore.run_hosted_tool_engine(
        "darwin", **{key: binding[key] for key in _ENGINE_ARGS}, run_id=receipts.id, question=question,
        context=context, provider=provider, model=model,
        tools=tools, request_model=dispatch, request_tool=effect, replay=replay,
        **({"select_tool_names": select_tool_names} if scope_edits else {}),
        **({"request_handoff": request_handoff} if descriptor.get("allow_host_handoff") else {}), **policy,
        **({"project_history_result": project_result} if project_results else {}),
        **({"project_history_context": project_context} if project_archives else {}),
        **({"prepare_history_results": live_sources.prepare} if live_sources is not None else {}),
    )
    if local_failure is not None:
        raise local_failure
    if budget_wait is not None and result.status == WORKER_BUDGET_WAIT:
        raise budget_wait
    if workflow_reader and receipts.workflow_review_source_changed():
        return ToolTurnResult(
            response_text=WORKFLOW_REVIEW_REVISION_NOTICE, tools_executed=executed,
            tool_stop=WORKFLOW_REVIEW_REVISION_CHANGED,
        )
    if result.status == "host_handoff" and result.host_handoff is not None and handoff_repair is not None:
        return ToolTurnResult(tools_executed=executed, draft_repair=handoff_repair, darwin_host_handoff=True)
    if result.status == "output_limit" and (recorded_cutoff := await output_cutoff_result()):
        return recorded_cutoff
    if result.status in {"model_attempt_limit", "tool_attempt_limit"}:
        host_completion = await check_host_completion(len(receipts.steps))
    if host_completion is not None and result.status in {
        "verified_draft_complete", "model_attempt_limit", "tool_attempt_limit",
    }:
        return verified_draft_result(host_completion, executed)
    if result.status == "invalid_tool_arguments" and (stop := darwin_argument_stop(receipts)):
        sequence, issue = stop
        return ToolTurnResult(response_text=darwin_argument_stop_notice(issue), tools_executed=executed,
                              tool_stop=TOOL_REJECTED, darwin_argument_stop_at=sequence)
    if result.status != "returned":
        raise UnsettledTurn(result.status, "The Darwin worker stopped at its last recorded operation")
    limit_reason = (result.termination_reason if binding.get("continue_after_limit")
                    and valid_darwin_limit_reason(result.termination_reason) else None)
    return ToolTurnResult(response_text=result.response, tools_executed=executed, darwin_limit_reason=limit_reason)
