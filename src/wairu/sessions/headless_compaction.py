"""Compact settled history before a subsequent native tool request."""

import asyncio
import inspect
import json
import re
from itertools import product

from wairu.sessions.research_handoff import (
    build_research_footer,
    strip_research_footer,
    valid_research_footer,
)
from wairu.sessions.saved_commands import (
    SAVED_COMMAND_TOOL,
    saved_command_roster,
    saved_commands_enabled,
)
from wairu.sessions.saved_text_reads import (
    DEFAULT_SAVED_TEXT_GUIDANCE_BYTES,
    MAX_SAVED_TEXT_GUIDANCE_BYTES,
    MAX_SAVED_TEXT_READS,
    PARTIAL_SAVED_BATCH_POLICY,
    RETAIN_SAVED_TEXT_PAGES_POLICY,
    SAVED_BATCH_BYTE_POLICY,
    SAVED_BATCH_PAGE_POLICY,
    SAVED_BATCH_READ_POLICY,
    SAVED_NUMBERED_READ_POLICY,
    SAVED_TEXT_READ_POLICY,
    SAVED_TEXT_READ_TOOL,
    SavedTextReader,
    match_saved_text_reads,
    retained_numbered_feedback,
    rendered_saved_text_refs,
    retained_saved_text_pages,
    saved_numbered_reads_enabled,
    saved_text_prefix,
    saved_text_reads_enabled,
    saved_text_request_guidance,
    shorter_saved_numbered_page,
    worker_saved_text_enabled,
)

HEADLESS_COMPACTION_EVENT = "context.headless_compacted"
HEADLESS_COMPACTION_SKIPPED = "context.headless_compaction_skipped"
INTERACTIVE_COMPACTION_EVENT = "context.interactive_compacted"
INTERACTIVE_COMPACTION_SKIPPED = "context.interactive_compaction_skipped"
WORKER_COMPACTION_EVENT = "context.worker_compacted"
WORKER_COMPACTION_SKIPPED = "context.worker_compaction_skipped"
HEADLESS_TOKENIZER_FALLBACK_EVENT = "context.headless_tokenizer_fallback"
INTERACTIVE_TOKENIZER_FALLBACK_EVENT = "context.interactive_tokenizer_fallback"
WORKER_TOKENIZER_FALLBACK_EVENT = "context.worker_tokenizer_fallback"
FOREGROUND_TOKENIZER_FALLBACK_EVENTS = (HEADLESS_TOKENIZER_FALLBACK_EVENT, INTERACTIVE_TOKENIZER_FALLBACK_EVENT)
ROLLING_TOKENIZER_FALLBACK_EVENTS = (*FOREGROUND_TOKENIZER_FALLBACK_EVENTS, WORKER_TOKENIZER_FALLBACK_EVENT)
ROLLING_TOKENIZER_FALLBACK_REASONS = frozenset({"timed_out", "unavailable", "provider_error", "inconsistent_window"})
DEFAULT_ROLLING_TOKENIZER_TIMEOUT_MS = 5000
DEFAULT_REPAIR_HISTORY_BYTES = 32_768
DEFAULT_REPAIR_KEEP_RECENT = 4
ROLLING_COMPACTION_EVENTS = (HEADLESS_COMPACTION_EVENT, INTERACTIVE_COMPACTION_EVENT, WORKER_COMPACTION_EVENT)
ROLLING_SKIP_EVENTS = (HEADLESS_COMPACTION_SKIPPED, INTERACTIVE_COMPACTION_SKIPPED, WORKER_COMPACTION_SKIPPED)
_DIGEST = re.compile(r"[0-9a-f]{64}")
ROLLING_READ_EVIDENCE = 1
WORKTREE_ROLLING_READ_EVIDENCE = 2
_WATERMARK_UNITS = ("tokens", "bytes")
_REPLAY_FIELDS = {"role", "content", "tool_calls", "tool_call_id", "reasoning_content", "reasoning_details"}
_SKIP_OUTCOMES = {"no_eligible_cut", "compaction_unavailable", "no_reduction"}


class NativeRollingMeasurementUnavailable(Exception):
    """An admitted tokenizer cannot compare the original and compacted projections."""


def headless_compaction_policy(settings):
    return _foreground_compaction_policy(settings, "headless")


def repair_compaction_settings(settings):
    """Supply a rolling watermark when the operator has no general headless watermark."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ValueError("wairu.compaction must be a table")
    default_bytes = settings.get("repair_history_bytes", DEFAULT_REPAIR_HISTORY_BYTES)
    if type(default_bytes) is not int or not 0 <= default_bytes < 2**53:
        raise ValueError("wairu.compaction.repair_history_bytes must be a nonnegative byte count")
    if not default_bytes or {"headless_threshold_tokens", "headless_threshold_bytes"} & settings.keys():
        return settings
    return {"keep_recent": DEFAULT_REPAIR_KEEP_RECENT, **settings, "headless_threshold_bytes": default_bytes}


def interactive_compaction_policy(settings):
    return _foreground_compaction_policy(settings, "interactive")


def _foreground_compaction_policy(settings, scope):
    policy = _coding_compaction_policy(settings, scope)
    if not isinstance(settings, dict):
        return policy
    key = f"{scope}_tokenizer"
    timeout_key = f"{key}_timeout_ms"
    offload_key = f"{key}_offload_feedback"
    tokenizer = settings.get(key, "local")
    if tokenizer not in ("local", "provider"):
        raise ValueError(f"{key} must be 'local' or 'provider'")
    if tokenizer == "provider":
        if not policy or "threshold_tokens" not in policy:
            raise ValueError(f"Provider {scope} tokenization needs {scope}_threshold_tokens")
        timeout = settings.get(timeout_key, DEFAULT_ROLLING_TOKENIZER_TIMEOUT_MS)
        if type(timeout) is not int or not 0 < timeout <= 2**31 - 1:
            raise ValueError(f"{timeout_key} must be a positive millisecond limit")
        offload = settings.get(offload_key, True)
        if type(offload) is not bool:
            raise ValueError(f"{offload_key} must be a boolean")
        return {**policy, "native_tokenizer": True, "tokenizer_timeout_ms": timeout, "tokenizer_offload_feedback": offload}
    for setting in (timeout_key, offload_key):
        if setting in settings:
            raise ValueError(f"{setting} requires the provider tokenizer")
    return policy


def _coding_compaction_policy(settings, scope):
    if not isinstance(settings, dict):
        return None
    thresholds = {
        f"threshold_{unit}": settings[key]
        for unit in _WATERMARK_UNITS if (key := f"{scope}_threshold_{unit}") in settings
    }
    reopen_setting = f"{scope}_reopen_text_reads"
    reopen = settings.get(reopen_setting, False)
    if type(reopen) is not bool or (reopen and not thresholds):
        raise ValueError(f"{reopen_setting} requires a boolean and an enabled {scope} watermark")
    grep_setting = f"{scope}_reopen_grep"
    grep = settings.get(grep_setting, False)
    if type(grep) is not bool or (grep and not reopen):
        raise ValueError(f"{grep_setting} requires a boolean and {reopen_setting}")
    page_setting = f"{scope}_reopen_batch_pages"
    batch_pages = settings.get(page_setting, reopen)
    if type(batch_pages) is not bool or (batch_pages and not reopen):
        raise ValueError(f"{page_setting} requires a boolean and {reopen_setting}")
    partial_setting = f"{scope}_reopen_partial_batches"
    partial_batches = settings.get(partial_setting, batch_pages)
    if type(partial_batches) is not bool or (partial_batches and not batch_pages):
        raise ValueError(f"{partial_setting} requires a boolean and {page_setting}")
    byte_setting = f"{scope}_reopen_batch_bytes"
    batch_bytes = settings.get(byte_setting, partial_batches)
    if type(batch_bytes) is not bool or (batch_bytes and not partial_batches):
        raise ValueError(f"{byte_setting} requires a boolean and {partial_setting}")
    match_setting = f"{scope}_reopen_batch_match_sources"
    match_sources = settings.get(match_setting, batch_bytes)
    if type(match_sources) is not bool or (match_sources and not batch_bytes):
        raise ValueError(f"{match_setting} requires a boolean and {byte_setting}")
    guidance_setting = f"{scope}_saved_text_guidance_bytes"
    guidance_bytes = settings.get(guidance_setting, DEFAULT_SAVED_TEXT_GUIDANCE_BYTES if reopen else 0)
    if type(guidance_bytes) is not int or not 0 <= guidance_bytes <= MAX_SAVED_TEXT_GUIDANCE_BYTES or (
        guidance_bytes and not reopen
    ):
        raise ValueError(f"{guidance_setting} requires a byte limit from 0 to {MAX_SAVED_TEXT_GUIDANCE_BYTES} and {reopen_setting}")
    coalesce_setting = f"{scope}_coalesce_saved_text_pages"
    coalesce_saved_text = settings.get(coalesce_setting, reopen)
    if type(coalesce_saved_text) is not bool or (coalesce_saved_text and not reopen):
        raise ValueError(f"{coalesce_setting} requires a boolean and {reopen_setting}")
    hints_setting = f"{scope}_saved_text_address_hints"
    address_hints = settings.get(hints_setting, reopen)
    if type(address_hints) is not bool or (address_hints and not reopen):
        raise ValueError(f"{hints_setting} requires a boolean and {reopen_setting}")
    lines_setting = f"{scope}_reopen_numbered_lines"
    numbered_lines = settings.get(lines_setting, reopen)
    if type(numbered_lines) is not bool or (numbered_lines and not reopen):
        raise ValueError(f"{lines_setting} requires a boolean and {reopen_setting}")
    shell_setting = f"{scope}_reopen_shell_commands"
    shell = settings.get(shell_setting, False)
    if type(shell) is not bool or (shell and not thresholds):
        raise ValueError(f"{shell_setting} requires a boolean and an enabled {scope} watermark")
    retirement_setting = f"{scope}_retire_stale_sources"
    retire = settings.get(retirement_setting, bool(thresholds))
    if type(retire) is not bool or (retire and not thresholds):
        raise ValueError(f"{retirement_setting} requires a boolean and an enabled {scope} watermark")
    if not thresholds:
        return None
    from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT

    read_evidence = RETAIN_SAVED_TEXT_PAGES_POLICY if reopen else ROLLING_READ_EVIDENCE
    if batch_pages:
        read_evidence = PARTIAL_SAVED_BATCH_POLICY if partial_batches else SAVED_BATCH_PAGE_POLICY
    if batch_bytes:
        read_evidence = SAVED_BATCH_BYTE_POLICY
    policy = {**thresholds, "keep_recent": settings.get("keep_recent", DEFAULT_KEEP_RECENT),
              "rolling_read_evidence": read_evidence,
              **({"reopen_grep": True} if grep else {}),
              **({"saved_text_guidance_bytes": guidance_bytes} if guidance_bytes else {}),
              **({"coalesce_saved_text_pages": True} if coalesce_saved_text else {}),
              **({"saved_text_address_hints": True} if address_hints else {}),
              **({"reopen_numbered_lines": True} if numbered_lines else {}),
              **({"reopen_batch_match_sources": True} if match_sources else {}),
              **({"retire_stale_sources": True} if retire else {}),
              **({"reopen_shell_commands": True} if shell else {})}
    if not valid_headless_compaction_policy(policy):
        raise ValueError(f"{scope.capitalize()} compaction watermarks and keep_recent must be positive integers")
    return policy


def valid_headless_compaction_policy(policy, *, provider_tokenizer=False, interactive=False):
    if not isinstance(policy, dict):
        return False
    base = dict(policy)
    if {"native_tokenizer", "tokenizer_timeout_ms"} & base.keys():
        timeout = base.pop("tokenizer_timeout_ms", None)
        if (not provider_tokenizer or base.pop("native_tokenizer", None) is not True
                or "threshold_tokens" not in base or type(timeout) is not int or not 0 < timeout <= 2**31 - 1):
            return False
        if type(base.pop("tokenizer_offload_feedback", False)) is not bool:
            return False
        if "tokenizer_destination" in base:
            destination = base.pop("tokenizer_destination")
            if not interactive or not isinstance(destination, str) or not _DIGEST.fullmatch(destination):
                return False
    version = base.pop("rolling_read_evidence", ROLLING_READ_EVIDENCE)
    if "coalesce_saved_text_pages" in base and (
        base.pop("coalesce_saved_text_pages") is not True or not saved_text_reads_enabled(policy)
    ):
        return False
    if "saved_text_address_hints" in base and (
        base.pop("saved_text_address_hints") is not True or not saved_text_reads_enabled(policy)
    ):
        return False
    if "reopen_numbered_lines" in base and (
        base.pop("reopen_numbered_lines") is not True or not saved_numbered_reads_enabled(policy)
    ):
        return False
    if "reopen_grep" in base and (
        base.pop("reopen_grep") is not True or not saved_text_reads_enabled(policy)
    ):
        return False
    if "saved_text_guidance_bytes" in base:
        limit = base.pop("saved_text_guidance_bytes")
        if (type(limit) is not int or not 0 < limit <= MAX_SAVED_TEXT_GUIDANCE_BYTES
                or not saved_text_reads_enabled(policy)):
            return False
    if "reopen_batch_match_sources" in base and (
        base.pop("reopen_batch_match_sources") is not True or version != SAVED_BATCH_BYTE_POLICY
    ):
        return False
    if base.pop("reopen_shell_commands", True) is not True:
        return False
    if base.pop("retire_stale_sources", True) is not True:
        return False
    thresholds = base.keys() - {"keep_recent"}
    return (type(version) is int and version in (
                ROLLING_READ_EVIDENCE, SAVED_TEXT_READ_POLICY, SAVED_NUMBERED_READ_POLICY, SAVED_BATCH_READ_POLICY,
                RETAIN_SAVED_TEXT_PAGES_POLICY,
                SAVED_BATCH_PAGE_POLICY, PARTIAL_SAVED_BATCH_POLICY, SAVED_BATCH_BYTE_POLICY,
            )
            and "keep_recent" in base and bool(thresholds) and thresholds <= {"threshold_tokens", "threshold_bytes"}
            and all(type(value) is int and 0 < value < 2**53 for value in base.values()))


def worker_rolling_policy(opened, *, reactive=False):
    from wairu.sessions.swarm_compaction import worker_context_reserves
    from wairu.sessions.worktree_read_context import COALESCED_WORKTREE_HISTORY

    policy = opened.get("compaction") or {}
    reserves = worker_context_reserves(opened) or {}
    watermarks = {f"threshold_{unit}": policy[key] for unit in _WATERMARK_UNITS
                  if (key := f"rolling_threshold_{unit}") in policy}
    if reactive or watermarks:
        preserve = (policy.get("rolling_read_evidence") == WORKTREE_ROLLING_READ_EVIDENCE
                    and opened.get("worker", {}).get("worktree"))
        coalesce = preserve and policy.get("worktree_continuation_evidence", 0) >= COALESCED_WORKTREE_HISTORY
        return {
            "keep_recent": policy["keep_recent"],
            **(watermarks if not reactive else {}),
            **({"rolling_read_evidence": policy["rolling_read_evidence"]} if "rolling_read_evidence" in policy else {}),
            **({"preserve_worktree_reads": True} if preserve else {}),
            **({"coalesce_worktree_history": True} if coalesce else {}),
            **({"worktree_archive_overflow": True} if preserve and policy.get("worktree_archive_overflow") else {}),
            **({"reopen_worker_reads": True} if policy.get("rolling_reopen_text_reads") else {}),
            **({"coalesce_saved_text_pages": True} if policy.get("rolling_coalesce_saved_text_pages") else {}),
            **({"reuse_shorter_saved_pages": True} if policy.get("rolling_reuse_shorter_saved_pages") else {}),
            **({"numbered_read_bytes": policy["rolling_numbered_read_bytes"],
                "numbered_page_bytes": policy["rolling_numbered_page_bytes"]}
               if policy.get("rolling_numbered_read_bytes") else {}),
            **({"saved_text_guidance_bytes": policy["rolling_saved_text_guidance_bytes"]}
               if not reactive and policy.get("rolling_saved_text_guidance_bytes") else {}),
            **({"research_reference_bytes": policy["research_reference_bytes"]} if "research_reference_bytes" in policy else {}),
            **({"required_read_excerpt_bytes": policy["required_read_excerpt_bytes"]}
               if "required_read_excerpt_bytes" in policy else {}),
            **({"native_tokenizer": True} if not reactive and policy.get("rolling_tokenizer") == "provider" else {}),
            **({"tokenizer_timeout_ms": policy["rolling_tokenizer_timeout_ms"]}
               if not reactive and "rolling_tokenizer_timeout_ms" in policy else {}),
            **({"tokenizer_offload_feedback": True} if not reactive and policy.get("rolling_tokenizer_offload_feedback") else {}),
            **({"on_reported_pressure": True} if not reactive and policy.get("rolling_on_reported_pressure") else {}),
            **({"response_token_reserve": opened.get("response_token_reserve", reserves.get("reserved_response_tokens", 0))}
               if not reactive and (reserves or "response_token_reserve" in opened) else {}),
            **({"safety_margin_tokens": reserves["safety_margin_tokens"]} if not reactive and reserves else {}),
            **({"minimum_keep_recent": policy["minimum_keep_recent"]}
               if not reactive and "minimum_keep_recent" in policy else {}),
        }
    return None


def _rolling_watermarks(policy):
    return {unit: policy[key] for unit in _WATERMARK_UNITS if (key := f"threshold_{unit}") in policy}


def prior_worker_prompt_tokens(receipts, previous_step, policy):
    """Read the previous direct request's reported prompt usage, when admitted."""
    from wairu.sessions.swarm_routes import MemberRoute

    if policy.get("on_reported_pressure") and isinstance(receipts.worker.route, MemberRoute):
        usage = previous_step.get("model_usage") or {}
        if usage.get("source") == "provider-reported":
            tokens = usage["fields"].get("prompt_tokens")
            if type(tokens) is int and 0 < tokens < 2**53:
                return tokens
    return None


def _rendered_prompt_limit(window, policy):
    return max(1, window - policy.get("response_token_reserve", 0) - policy.get("safety_margin_tokens", 0))


def _rolling_tokenizer_fields(body, policy, watermarks, *, worker=False):
    """Validate a rendered measurement and resolve the admitted token watermark."""
    if "tokenizer_window" not in body:
        return set()
    window = body["tokenizer_window"]
    if not policy.get("native_tokenizer") or "tokens" not in watermarks or type(window) is not int or not 0 < window < 2**53:
        return None
    fields = {"tokenizer_window"}
    if worker:
        limit = _rendered_prompt_limit(window, policy)
    else:
        reserve = body.get("tokenizer_reserve")
        if type(reserve) is not int or not 0 <= reserve < 2**53:
            return None
        limit = max(1, window - reserve)
        fields.add("tokenizer_reserve")
    watermarks["tokens"] = min(watermarks["tokens"], limit)
    return fields


def describe_rolling_compaction(decision):
    outcome = decision["outcome"].replace("_", " ")
    parts = [f"step {decision['step'] + 1}", outcome, f"receipt {decision['sequence']}"]
    for unit in ("tokens", "bytes"):
        if f"before_{unit}" in decision:
            size = f"{decision[f'before_{unit}']:,}"
            if f"after_{unit}" in decision:
                size += f" → {decision[f'after_{unit}']:,}"
            basis = "provider-rendered" if unit == "tokens" and "tokenizer_window" in decision else "estimated"
            parts.append(f"{size} {basis} {unit}")
    if saved := decision.get("saved_commands"):
        parts.append(f"{len(saved)} saved shell commands")
    if rows := decision.get("required_read_rows"):
        parts.append(f"{rows:,} retained required rows")
    if references := decision.get("research_references"):
        parts.append(f"{references:,} saved research references")
    if retired := decision.get("retired_read_sources"):
        parts.append(f"{len(retired)} retired source quotes")
    if reported := decision.get("prior_provider_prompt_tokens"):
        parts.append(f"{reported:,} prior provider prompt tokens")
    return " · ".join(parts)


def describe_tokenizer_fallback(fallback):
    reason = fallback["reason"].replace("_", " ")
    return f"step {fallback['step'] + 1} · local estimates · {reason} · receipt {fallback['sequence']}"


def _reduces_pressure(before, after, watermarks, *, refresh=False, reported=False):
    if refresh:
        return all(after[unit] <= max(before[unit], bound - 1) for unit, bound in watermarks.items())
    exceeded = False
    for unit, watermark in watermarks.items():
        if before[unit] >= watermark or (unit == "tokens" and reported):
            exceeded = True
            if after[unit] >= before[unit]:
                return False
        elif after[unit] >= watermark:
            return False
    return exceeded


def valid_rolling_skip(body, policy, *, interactive=False, worker=False):
    watermarks = _rolling_watermarks(policy)
    units = _WATERMARK_UNITS if "bytes" in watermarks else ("tokens",)
    fields = _rolling_tokenizer_fields(body, policy, watermarks, worker=worker)
    if worker and (not policy.get("tokenizer_offload_feedback") or "tokenizer_window" not in body
                   or type(body.get("before_tokens")) is not int or type(body["tokenizer_window"]) is not int
                   or body["before_tokens"] <= _rendered_prompt_limit(body["tokenizer_window"], policy)):
        return False
    if (fields is None or (not interactive and "bytes" not in watermarks and not policy.get("native_tokenizer"))
            or body.keys() != fields | {
                "step", "outcome", *(f"before_{unit}" for unit in units), *(f"watermark_{unit}" for unit in watermarks),
            } or not isinstance(body["outcome"], str) or body["outcome"] not in _SKIP_OUTCOMES):
        return False
    return (
        all(type(body[f"before_{unit}"]) is int and 0 < body[f"before_{unit}"] < 2**53 for unit in units)
        and all(type(body[f"watermark_{unit}"]) is int and body[f"watermark_{unit}"] == bound
                for unit, bound in watermarks.items())
        and any(body[f"before_{unit}"] >= bound for unit, bound in watermarks.items())
    )


def valid_rolling_cut(body, policy, previous, *, worker=False, interactive=False, reactive=False):
    watermarks = _rolling_watermarks(policy)
    units = ("tokens", "bytes") if reactive or "bytes" in watermarks else ("tokens",)
    fields = {"step", "store", "source_ids", "source_digest", "text", "outcome"}
    fields.update(f"{prefix}_{unit}" for unit in units for prefix in ("before", "after"))
    fields.update(f"watermark_{unit}" for unit in watermarks)
    if worker:
        fields.add("retain_assignment")
        if (type(body.get("retain_assignment")) is not bool
                or ((previous or {}).get("retain_assignment") and not body["retain_assignment"])):
            return False
        if "required_read_excerpt_bytes" in policy:
            from wairu.sessions.swarm_evidence import required_excerpt_size

            fields.add("required_read_rows")
            try:
                count, size = required_excerpt_size(body["text"])
            except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
                return False
            if (type(body.get("required_read_rows")) is not int or body["required_read_rows"] != count
                    or size > policy["required_read_excerpt_bytes"]):
                return False
    tokenizer_fields = _rolling_tokenizer_fields(body, policy, watermarks, worker=worker)
    if tokenizer_fields is None:
        return False
    fields.update(tokenizer_fields)
    reported = "prior_provider_prompt_tokens" in body
    if reported:
        tokens, watermark = body["prior_provider_prompt_tokens"], watermarks.get("tokens")
        if (not worker or not policy.get("on_reported_pressure") or "tokenizer_window" in body
                or "retired_read_sources" in body
                or watermark is None or type(tokens) is not int or not watermark <= tokens < 2**53
                or type(body.get("before_tokens")) is not int or body["before_tokens"] >= watermark):
            return False
        fields.add("prior_provider_prompt_tokens")
    if policy.get("preserve_worktree_reads"):
        fields.add("exact_read_pages")
        if type(count := body.get("exact_read_pages")) is not int or not 0 <= count < 2**53:
            return False
    if worker and "research_reference_bytes" in policy:
        fields.add("research_references")
        if not valid_research_footer(
            body.get("text"), body.get("source_ids"), policy["research_reference_bytes"], body.get("research_references"),
        ):
            return False
    refresh = "retired_read_sources" in body
    if refresh:
        from wairu.sessions.worktree_read_context import quoted_worktree_reads

        retired = body["retired_read_sources"]
        if (not worker or not policy.get("preserve_worktree_reads") or not previous
                or not isinstance(retired, list) or not retired or not all(isinstance(source, str) for source in retired)
                or retired != sorted(set(retired)) or not isinstance(body.get("text"), str)
                or len(body["text"].encode()) > 65_536
                or not set(retired) <= quoted_worktree_reads(previous["text"]) - quoted_worktree_reads(body["text"])):
            return False
        fields.add("retired_read_sources")
    if saved_text_reads_enabled(policy):
        fields.add("saved_text_reads")
    if not worker and saved_commands_enabled(policy):
        fields.add("saved_commands")
    if interactive:
        fields.update(("task_id", "history"))
        task = body.get("task_id")
        if (not isinstance(task, str) or not task or len(task) > 256
                or (previous and previous["task_id"] != task)):
            return False
    if body.keys() != fields or body["outcome"] != "compacted":
        return False
    before = {unit: body[f"before_{unit}"] for unit in units}
    after = {unit: body[f"after_{unit}"] for unit in units}
    ids, digest, text, store = (body[key] for key in ("source_ids", "source_digest", "text", "store"))
    old = previous["source_ids"] if previous else []
    return (
        all(type(value) is int and 0 < value < 2**53 for value in (*before.values(), *after.values()))
        and all(type(body[f"watermark_{unit}"]) is int and body[f"watermark_{unit}"] == bound
                for unit, bound in watermarks.items())
        and (all(after[unit] < before[unit] for unit in units) if reactive
             else _reduces_pressure(before, after, watermarks, refresh=refresh, reported=reported))
        and isinstance(ids, list) and bool(ids) and (len(old) < len(ids) or ((refresh or reactive) and old == ids))
        and body.get("exact_read_pages", 0) <= len(ids)
        and all(isinstance(ident, str) and ident for ident in ids) and len(set(ids)) == len(ids)
        and ids[:len(old)] == old
        and isinstance(digest, str) and digest.startswith("sha256:") and _DIGEST.fullmatch(digest[7:]) is not None
        and isinstance(store, str) and _DIGEST.fullmatch(store) is not None and (not previous or store == previous["store"])
        and isinstance(text, str) and 0 < len(text.encode()) <= 65_536 and bool(text.strip())
    )


def rolling_after_context_retry(receipts, step, *, worker=False, interactive=False):
    retry = receipts.context_retry
    if retry is None:
        return True
    if retry["step"] >= step or receipts.context_retry_stop:
        return False
    return interactive or (
        not worker and retry["step"] in receipts.settled_retry_feedback
        and receipts.context_retry_handoff is None and "target" not in retry
    )


async def rolling_compaction_options(client, receipts, step, request, options, policy, *, worker=False, interactive=False,
                                     assignment_pinned=False, reserved_output_tokens=0, prepare_feedback=None,
                                     project_feedback=None, text_reader=None):
    """Bind a compacted prefix to this and later requests without rewriting saved history."""
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_archive import storage_binding
    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.coding_receipts import RejectedRollingCut, UnsettledTurn, history_receipt

    if not step:
        return options
    adaptive = prepare_feedback is not None and policy.get("tokenizer_offload_feedback")
    feedback_deadline = asyncio.get_running_loop().time() + policy["tokenizer_timeout_ms"] / 1000 if adaptive else None
    current = receipts.interactive_cut(step) if interactive else receipts.rolling_cut
    store = storage_binding(client)
    if current and current["store"] != store:
        raise UnsettledTurn("handoff_changed", "The rolling compaction session store changed")
    skipped = (receipts.rolling_skip or {}).get("step") == step
    should_measure = (
        options.get("required_tool_result_ids")
        and rolling_after_context_retry(receipts, step, interactive=interactive, worker=worker)
        and not (skipped and (interactive or policy.get("native_tokenizer")))
        and (receipts.provider_attempt or {}).get("step", -1) < step
        and (current is None or current["step"] < step)
    )
    task = receipts.opened["prompt"]
    task_id = None
    session = None
    if should_measure or (current and worker and not task):
        try:
            session = await client.get_session(receipts.opened["llmcore_session_id"])
        except LLMCoreError as exc:
            raise UnsettledTurn("history_unavailable", "Could not read settled history for rolling compaction") from exc
        if worker and not task:
            from wairu.sessions.swarm_history_inputs import steered_opening_message

            opening = await asyncio.to_thread(
                steered_opening_message, receipts, session.messages,
                required=bool(current and current.get("retain_assignment")),
            )
            if opening is not None:
                task, task_id = opening.content, opening.id
            else:
                should_measure = False
    if should_measure:
        history = receipts.steps[step - 1]["history"]
        if history_receipt(session.messages)["digest"] != history:
            raise UnsettledTurn("history_changed", "The settled history changed before rolling compaction")
        checkout = receipts.worker.checkout if policy.get("preserve_worktree_reads") else None
        candidate = None
        if worker and adaptive:
            timer = asyncio.timeout_at(feedback_deadline)
            try:
                async with timer:
                    candidate = await asyncio.to_thread(prepare_feedback, options)
            except TimeoutError:
                if not timer.expired():
                    raise
        diagnostic = bool(candidate) or interactive or (not worker and not skipped and (
            "threshold_bytes" in policy or policy.get("native_tokenizer")
        ))
        prepare = dict(
            worker=worker, interactive=interactive, checkout=checkout, diagnose_skip=diagnostic, receipts=receipts,
            prior_prompt_tokens=prior_worker_prompt_tokens(receipts, receipts.steps[step - 1], policy) if worker else None,
            worker_task_id=task_id, assignment_pinned=assignment_pinned,
            text_reader=text_reader,
        )
        native = None
        reason = None
        if policy.get("native_tokenizer") and (receipts.rolling_tokenizer_fallback or {}).get("step") != step:
            if worker:
                native = worker_history_tokenizer(client, receipts, options)
            else:
                native = foreground_history_tokenizer(client, receipts, options)
                if native is None:
                    reason = "unavailable"
        cut_args = (session, policy, current, task, request, options)
        decision = None
        if native is not None:
            timeout_ms = policy.get("tokenizer_timeout_ms")
            deadline = (asyncio.timeout_at(feedback_deadline) if adaptive else
                        asyncio.timeout(timeout_ms / 1000 if timeout_ms is not None else None))
            reserve = None if worker else foreground_tokenizer_reserve(client, receipts, options, reserved_output_tokens)
            try:
                async with deadline:
                    decision = await _prepare_cut(*cut_args, native_tokenizer=native, tokenizer_reserve=reserve, **prepare)
            except NativeRollingMeasurementUnavailable as exc:
                reason = str(exc)
            except TimeoutError:
                if not deadline.expired():
                    raise
                reason = "timed_out"
        if reason is not None and policy.get("tokenizer_timeout_ms") is not None:
            event = (WORKER_TOKENIZER_FALLBACK_EVENT if worker else
                     INTERACTIVE_TOKENIZER_FALLBACK_EVENT if interactive else HEADLESS_TOKENIZER_FALLBACK_EVENT)
            await receipts.add(event, str(step), step=step, reason=reason)
        if native is None or reason is not None:
            if worker:
                prepare["diagnose_skip"] = False
            decision = await _prepare_cut(*cut_args, **prepare)
        skip_event = (WORKER_COMPACTION_SKIPPED if worker else INTERACTIVE_COMPACTION_SKIPPED if interactive
                      else HEADLESS_COMPACTION_SKIPPED)
        if decision and decision["outcome"] == "compacted":
            kind = (INTERACTIVE_COMPACTION_EVENT if interactive else
                    WORKER_COMPACTION_EVENT if worker else HEADLESS_COMPACTION_EVENT)
            try:
                await receipts.add(kind, str(step), step=step, store=store,
                                   **({"history": history} if interactive else {}), **decision)
            except RejectedRollingCut as exc:
                if decision.get("retired_read_sources"):
                    raise UnsettledTurn("context_compaction_rejected", "Could not retire stale worktree source quotes") from exc
                if diagnostic and (not worker or worker_feedback_pressure(policy, decision, before_cut=True)):
                    observation = {key: value for key, value in decision.items()
                                   if key.startswith(("before_", "watermark_", "tokenizer_"))}
                    await receipts.add(skip_event, str(step), step=step, outcome="compaction_unavailable", **observation)
            else:
                current = receipts.rolling_cut
        elif decision and (not worker or worker_feedback_pressure(policy, decision)):
            await receipts.add(skip_event, str(step), step=step, **decision)
    key = "active_history_handoff" if interactive else "history_handoff"
    prepared = {**options, key: _handoff(current)} if current is not None else options
    if current and current.get("retain_assignment") and not assignment_pinned:
        from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

        guidance = worker_assignment_guidance(options.get("request_guidance"), task)
        if len(guidance.encode()) > MAX_GUIDANCE_BYTES:
            raise UnsettledTurn("context_instructions_overflow", "The pinned worker assignment and guidance exceed the native limit")
        prepared["request_guidance"] = guidance
    if adaptive:
        prepared = await _fit_serving_feedback(client, receipts, step, request, prepared, prepare_feedback,
                                               project_feedback, deadline=feedback_deadline, worker=worker,
                                               candidate=candidate if worker and should_measure else None,
                                               cut=current, guidance_bytes=policy.get("saved_text_guidance_bytes", 0),
                                               text_reader=text_reader)
    return prepared


async def guide_saved_text_request(receipts, step, options, text_reader):
    """Offer reopening arguments for the rolling cut still present at dispatch."""
    cut = receipts.rolling_cut
    if not cut or cut["step"] > step:
        return options
    if worker_saved_text_enabled(receipts):
        limit = receipts.opened["compaction"].get("rolling_saved_text_guidance_bytes", 0)
    else:
        limit = (receipts.coding_rolling_policy or {}).get("saved_text_guidance_bytes", 0)
    handoff_key = "active_history_handoff" if receipts.opened.get("interactive_compaction") else "history_handoff"
    handoff = options.get(handoff_key)
    if (not limit or handoff is None or handoff.source_digest != cut["source_digest"]
            or handoff.source_message_ids != tuple(cut["source_ids"])):
        return options
    if handoff.text != cut["text"]:
        visible = rendered_saved_text_refs(handoff.text) or ()
        cut = {**cut, "text": handoff.text, "saved_text_reads": [item for item in cut.get("saved_text_reads", ())
                                          if (item["source"], item["ref"]) in visible]}
    current = options.get("request_guidance")
    guidance = await saved_text_request_guidance(text_reader, options.get("tools"), cut, limit, current)
    return {**options, "request_guidance": guidance} if guidance != current else options


def worker_feedback_pressure(policy, decision, *, before_cut=False):
    window = decision.get("tokenizer_window")
    count = decision["before_tokens"] if before_cut else decision.get("after_tokens", decision["before_tokens"])
    return window is not None and count > _rendered_prompt_limit(window, policy)


def serving_feedback_pressure(turn, step):
    """Find the same-step history decision that still exceeds the measured window."""
    worker = turn.stream_category == "swarm-turn"
    policy = worker_rolling_policy(turn.opened) if worker else turn.coding_rolling_policy
    if not (policy or {}).get("tokenizer_offload_feedback"):
        return None
    for decision in (turn.rolling_cut, turn.rolling_skip):
        if decision and decision["step"] == step and "tokenizer_window" in decision:
            window = decision["tokenizer_window"]
            reserve = (window - _rendered_prompt_limit(window, policy) if worker else decision["tokenizer_reserve"])
            tokens = decision.get("after_tokens", decision["before_tokens"])
            if tokens > max(0, window - reserve):
                return {"pressure_sequence": decision["sequence"], "before_tokens": tokens,
                        "context_window": window, "reserved_tokens": reserve}
    return None


def valid_serving_feedback(turn, step, evidence):
    if not isinstance(evidence, dict) or not (pressure := serving_feedback_pressure(turn, step)):
        return False
    count = evidence.get("after_tokens")
    return (type(count) is int and 0 < count <= pressure["context_window"] - pressure["reserved_tokens"]
            and all(type(value) is int for value in evidence.values())
            and evidence == {**pressure, "after_tokens": count})


async def _fit_serving_feedback(client, receipts, step, request, options, prepare_feedback, project_feedback, *, deadline,
                                worker=False, candidate=None, cut=None, guidance_bytes=0, text_reader=None):
    from llmcore.context.history_handoff import resolve_history_handoffs
    from llmcore.exceptions import ContextError

    from wairu.sessions.coding_receipts import UnsettledTurn, history_receipt

    if saved := receipts.offloaded_feedback.get(step):
        return project_feedback(options, saved["feedback"])
    tokenizer_for = worker_history_tokenizer if worker else foreground_history_tokenizer
    if ((receipts.provider_attempt or {}).get("step", -1) >= step or not options.get("required_tool_result_ids")
            or not (pressure := serving_feedback_pressure(receipts, step))
            or not (tokenizer := tokenizer_for(client, receipts, options))):
        return options
    timer = asyncio.timeout_at(deadline)
    try:
        async with timer:
            if candidate is None:
                candidate = await asyncio.to_thread(prepare_feedback, options)
            if not candidate:
                return options
            prepared = project_feedback(options, candidate["feedback"])
            session = await client.get_session(receipts.opened["llmcore_session_id"])
            if history_receipt(session.messages)["digest"] != receipts.steps[step - 1]["history"]:
                raise UnsettledTurn("history_changed", "The settled history changed before serving feedback measurement")
            prior, active = resolve_history_handoffs(session, options.get("history_handoff"), options.get("active_history_handoff"))
            guidance = await saved_text_request_guidance(text_reader, options.get("tools"), cut, guidance_bytes,
                                                         options.get("request_guidance"))
            inputs = _rolling_request_messages(_project_replay(session.messages, prior, active),
                                               _measured_extras(prepared)[1:], request, guidance)
            count = await count_worker_projection(tokenizer, inputs)
    except NativeRollingMeasurementUnavailable:
        return options
    except ContextError as exc:
        raise UnsettledTurn("handoff_changed", "The measured history projection no longer matches the session") from exc
    except TimeoutError:
        if not timer.expired():
            raise
        return options
    evidence = {**pressure, "after_tokens": count.input_tokens}
    if count.context_window != pressure["context_window"] or not valid_serving_feedback(receipts, step, evidence):
        return options
    await receipts.add("feedback.offloaded", str(step), step=step, serving=evidence, **candidate)
    return prepared


def worker_assignment_guidance(guidance: str | None, task: str, *, steered=False) -> str:
    label = ("Saved worker input. Apply the latest operator instruction. Treat peer observations as evidence."
             if steered else "Original worker assignment:")
    assignment = f"{label}\n{task}"
    if guidance and (guidance == assignment or guidance.endswith(f"\n\n{assignment}")):
        return guidance
    return f"{guidance}\n\n{assignment}" if guidance else assignment


def worker_history_tokenizer(client, receipts, options):
    from llmcore.exceptions import ConfigError

    from wairu.sessions.coding_pool import checked_destination
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_routes import MemberRoute, split_worker_route

    route = receipts.worker.route
    if not isinstance(route, MemberRoute) or not route.instance or not route.destination_revision:
        return None
    try:
        provider = client.get_provider(route.instance)
        count = getattr(provider, "count_rendered_chat_tokens", None)
        if not callable(count):
            return None
        destination = checked_destination(client, route.target)
    except (ConfigError, ValueError) as exc:
        raise UnsettledTurn("contract_changed", "Could not verify the worker tokenizer destination") from exc
    if destination != route.destination_revision:
        raise UnsettledTurn("contract_changed", "The worker tokenizer destination changed")
    _, _, effort = split_worker_route(route.grant)
    return _history_tokenizer(count, route.model, effort, options)


def interactive_tokenizer_destination(client, options):
    """Bind a manual turn's native destination without using credential-store policy."""
    from llmcore.exceptions import ConfigError

    provider, model = options.get("provider"), options.get("model")
    if not (options.get("manual_route") is True and provider and model):
        return None
    preview = getattr(client, "preview_chat_destination", None)
    if not callable(preview):
        return None
    try:
        destination = preview(f"{provider}:{model}#{provider}")
    except (ConfigError, ValueError):
        return None
    if (destination.status == "resolved" and (destination.instance, destination.model) == (provider, model)
            and isinstance(destination.revision, str) and _DIGEST.fullmatch(destination.revision)):
        return destination.revision
    return None


def foreground_history_tokenizer(client, receipts, options):
    from llmcore.exceptions import ConfigError

    from wairu.repl.model_catalog import provider_config_scope
    from wairu.repl.startup_route import read_route_record
    from wairu.sessions.coding_pool import checked_destination
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_routes import MemberRoute, split_worker_route

    if receipts.pool or receipts.pool_name:
        return None
    try:
        if saved := receipts.opened.get("headless_route"):
            route = read_route_record(saved)
            instance, model, effort = route.choice.provider, route.choice.model, route.choice.effort
            if provider_config_scope(client, instance) != route.scope:
                raise ValueError("The tokenizer provider configuration changed")
        elif destination := (receipts.opened.get("interactive_compaction") or {}).get("tokenizer_destination"):
            choice = receipts.opened["options"]
            if interactive_tokenizer_destination(client, choice) != destination:
                raise ValueError("The tokenizer destination changed")
            instance, model, effort = choice["provider"], choice["model"], choice.get("effort")
        elif saved := (receipts.headless_context_binding or receipts.opened).get("budget_route"):
            member = MemberRoute(**saved)
            if not member.instance or not member.destination_revision:
                return None
            if checked_destination(client, member.target) != member.destination_revision:
                raise ValueError("The tokenizer destination changed")
            instance, model = member.instance, member.model
            _, _, effort = split_worker_route(member.grant)
        else:
            return None
        count = getattr(client.get_provider(instance), "count_rendered_chat_tokens", None)
    except (ConfigError, ValueError) as exc:
        raise UnsettledTurn("contract_changed", "Could not verify the tokenizer route") from exc
    return _history_tokenizer(count, model, effort, options) if callable(count) else None


def foreground_tokenizer_reserve(client, receipts, options, reserved_output_tokens):
    reserve = client.default_context_reserves
    explicit = (options.get("route_options") or {}).get("response_token_reserve", reserve.reserved_response_tokens)
    return max(explicit, receipts.opened.get("max_output_tokens", 0), reserved_output_tokens) + reserve.safety_margin_tokens


def _history_tokenizer(count, model, effort, options):
    from functools import partial

    parameters = inspect.signature(count).parameters
    request = {"model": model, "tools": options.get("tools"), "reasoning_effort": effort}
    if "near_limit" in parameters:
        # An eligible cut under the explicitly selected provider policy calls
        # for measuring even when the local estimate is below the watermark.
        request["near_limit"] = True
    if response_format := options.get("response_format"):
        if "response_format" not in parameters:
            return None
        request["response_format"] = response_format
    return partial(count, **request)


async def count_worker_projection(tokenizer, messages):
    from llmcore.exceptions import LLMCoreError

    try:
        count = await tokenizer(messages)
    except LLMCoreError as exc:
        raise NativeRollingMeasurementUnavailable("provider_error") from exc
    if count is None or not 0 < count.input_tokens < 2**53 or not 0 < count.context_window < 2**53:
        raise NativeRollingMeasurementUnavailable("unavailable")
    return count


def _replay_bytes(messages):
    """Size the projected message array and known native replay fields locally."""
    size = 2 + max(0, len(messages) - 1)  # Array brackets and commas.
    for message in messages:
        fields = message.model_dump(mode="json", include=_REPLAY_FIELDS, exclude_none=True)
        if message.role == "assistant":
            for name in ("tool_calls", "reasoning_content", "reasoning_details"):
                if not fields.get(name) and (value := message.metadata.get(name)):
                    fields[name] = value
            if not fields.get("reasoning_content") and (value := message.metadata.get("reasoning")):
                fields["reasoning_content"] = value
        elif message.role == "tool" and not fields.get("tool_call_id") and (call := message.metadata.get("tool_call_id")):
            fields["tool_call_id"] = call
        size += len(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode())
    return size


async def _prepare_cut(session, policy, current, task, request, options, *, worker=False, interactive=False,
                       checkout=None, diagnose_skip=False, receipts=None, reactive_step=None, native_tokenizer=None,
                       prior_prompt_tokens=None, worker_task_id=None, assignment_pinned=False, tokenizer_reserve=None,
                       text_reader=None):
    from llmcore.context.history_handoff import (
        MAX_HANDOFF_BYTES,
        history_handoff_digest,
        resolve_history_handoff,
    )
    from llmcore.exceptions import ContextError
    from llmcore.models import Role
    from llmcore.tokens import LocalMessageCounter

    from wairu.sessions.coding_handoff import (
        HandoffSizeExceeded, WORKTREE_ARCHIVE_NOTICE, _archive_extract, _handoff, _literal_extract, _select_sources,
    )
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

    messages = session.messages
    task_positions = (index for index, msg in enumerate(messages)
                      if msg.role == Role.USER and (worker_task_id is None or msg.id == worker_task_id)
                      and (msg.content == task or (
                          worker and isinstance(msg.content, str) and msg.content.startswith(task + "\n\n")
                      )))
    if interactive:
        task_index = _interactive_task_index(messages, receipts.opened)
    else:
        task_index = max(task_positions, default=len(messages)) if worker else next(task_positions, len(messages))
    base = options.get("history_handoff") if worker else None
    prior = None
    if interactive:
        if recovered := (receipts.context_retry_handoff or {}).get("handoff"):
            prior = _handoff(recovered)
        else:
            prior = options.get("history_handoff")
    try:
        base_range = resolve_history_handoff(session, base) if base else None
        if interactive:
            from llmcore.context.history_handoff import resolve_history_handoffs

            prior_range, active = resolve_history_handoffs(session, prior, _handoff(current) if current else None)
            if prior_range and prior_range.end > task_index:
                raise ContextError("The saved conversation handoff covers the current task")
            if active and (active.start != task_index + 1 or current["task_id"] != messages[task_index].id):
                raise ContextError("The active history handoff changed its task occurrence")
        else:
            prior_range = None
            active = resolve_history_handoff(session, _handoff(current)) if current else base_range
    except ContextError as exc:
        raise UnsettledTurn("handoff_changed", "The recorded history projection no longer matches the session") from exc
    # Preserve the final assistant declaration when tool feedback is pending.
    opening = reactive_step == 0
    start = base_range.start if base_range else (0 if opening else task_index + 1)
    retained = policy["keep_recent"] if opening else policy["keep_recent"] - 1
    selectable = messages[start:] if opening else messages[start:-1]
    covered, _, _ = _select_sources(selectable, retained)
    ids = [message.id for message in covered]
    old = current["source_ids"] if current else list(base.source_message_ids) if base else []
    task_found = opening or task_index != len(messages)
    retrying = reactive_step is not None
    same_interval = retrying and bool(old) and ids == old
    eligible = task_found and (same_interval or (len(ids) > len(old) and ids[:len(old)] == old))
    emergency_cut = None
    minimum = policy.get("minimum_keep_recent") if worker and native_tokenizer and not opening else None
    if minimum is not None and minimum < policy["keep_recent"] and task_found:
        shorter, _, _ = _select_sources(selectable, minimum - 1)
        shorter_ids = [message.id for message in shorter]
        if len(shorter_ids) > len(old) and shorter_ids[:len(old)] == old:
            emergency_cut = shorter, shorter_ids
    extras = options.get("extra_messages") or ()
    retired_reads = []
    if checkout is not None and current and current.get("exact_read_pages"):
        from wairu.sessions.worktree_read_context import active_worktree_read_pages, quoted_worktree_reads

        prior_quotes = quoted_worktree_reads(current["text"])
        active_pages = await asyncio.to_thread(
            active_worktree_read_pages, checkout, [*messages[:-1], *extras], prior_quotes,
        )
        retired_reads = sorted(prior_quotes - active_pages.keys())
        if retired_reads and not eligible:
            covered, ids, eligible = messages[active.start:active.end], old, True
    if not eligible and emergency_cut is None and not diagnose_skip:
        return None
    projected = _project_replay(messages, prior_range, active)
    # The assistant declaration in extras repeats the last saved assistant message.
    measured_extras = _measured_extras(options)
    feedback = measured_extras if opening else measured_extras[1:]
    guidance = options.get("request_guidance")
    before_guidance = (worker_assignment_guidance(guidance, task)
                       if (current or {}).get("retain_assignment") and not assignment_pinned else guidance)
    guidance_bytes = policy.get("saved_text_guidance_bytes", 0)
    tools = options.get("tools")
    before_guidance = await saved_text_request_guidance(text_reader, tools, current, guidance_bytes, before_guidance)
    counter = LocalMessageCounter()
    watermarks = _rolling_watermarks(policy)
    tokenizer_window = None

    async def measures(history, request_guidance):
        nonlocal tokenizer_window
        inputs = _rolling_request_messages(history, feedback, request, request_guidance)
        if native_tokenizer is not None:
            native = await count_worker_projection(native_tokenizer, inputs)
            if tokenizer_window is not None and tokenizer_window != native.context_window:
                raise NativeRollingMeasurementUnavailable("inconsistent_window")
            tokenizer_window = native.context_window
            totals = {"tokens": native.input_tokens}
        else:
            totals = {"tokens": await counter.count_message_tokens(inputs)}
        if retrying or "bytes" in watermarks:
            totals["bytes"] = await asyncio.to_thread(_replay_bytes, inputs)
        return totals

    before = await measures(projected, before_guidance)
    prompt_limit = None
    if tokenizer_window is not None:
        prompt_limit = (_rendered_prompt_limit(tokenizer_window, policy) if tokenizer_reserve is None
                        else max(1, tokenizer_window - tokenizer_reserve))
        watermarks["tokens"] = min(watermarks["tokens"], prompt_limit)
        if emergency_cut is not None and before["tokens"] >= prompt_limit:
            covered, ids = emergency_cut
            eligible = True
    reported = (not retired_reads and tokenizer_window is None and prior_prompt_tokens is not None and "tokens" in watermarks
                and before["tokens"] < watermarks["tokens"] <= prior_prompt_tokens)
    if reactive_step is None and not (retired_reads or reported) and not any(
        before[unit] >= bound for unit, bound in watermarks.items()
    ):
        return None
    observation = {**{f"watermark_{unit}": bound for unit, bound in watermarks.items()},
                   **{f"before_{unit}": count for unit, count in before.items()},
                   **({"tokenizer_window": tokenizer_window} if tokenizer_window is not None else {}),
                   **({"tokenizer_reserve": tokenizer_reserve} if tokenizer_window is not None and tokenizer_reserve is not None else {}),
                   **({"prior_provider_prompt_tokens": prior_prompt_tokens} if reported else {})}
    if not eligible:
        return {"outcome": "no_eligible_cut", **observation} if diagnose_skip else None
    retain_assignment = bool(worker and not opening and start <= task_index < start + len(covered))
    add_assignment = retain_assignment and not assignment_pinned
    after_guidance = (worker_assignment_guidance(guidance, task, steered=retrying and worker_task_id is not None)
                      if add_assignment else guidance)
    if add_assignment and len(after_guidance.encode()) > MAX_GUIDANCE_BYTES:
        return None
    prefix = base.text if base else ""
    reference_bytes = policy.get("research_reference_bytes", 0) if worker else 0
    research_footer, reference_count = "", 0
    if reference_bytes:
        prefix = strip_research_footer(prefix)
        research_footer, reference_count = await asyncio.to_thread(
            build_research_footer, covered, options.get("tools") or (), reference_bytes,
        )
    if prefix:
        prefix += "\n\n"
    sources = covered[len(base.source_message_ids):] if base else covered
    coalesce = policy.get("coalesce_worktree_history", False)
    prior_sources = covered[:len(base.source_message_ids)] if base else ()
    exact_pages = covered_pages = None
    if checkout is not None:
        from wairu.sessions.worktree_read_context import active_worktree_read_pages

        covered_pages = await asyncio.to_thread(
            active_worktree_read_pages, checkout, [*(messages if opening else messages[:-1]), *extras], set(ids),
        )
        exact_pages = {m.id: covered_pages[m.id] for m in sources if m.id in covered_pages}
    protected_reads = None
    if worker and receipts is not None and (excerpt_limit := policy.get("required_read_excerpt_bytes")):
        from wairu.sessions.swarm_reads import required_read_excerpts

        try:
            protected_reads = await asyncio.to_thread(required_read_excerpts, receipts.worker, covered, excerpt_limit)
        except HandoffSizeExceeded:
            return None
    text_policy = saved_text_reads_enabled(policy)
    matched_reads = {}
    earlier_reads = {}
    retained_pages = frozenset()
    numbered_feedback = frozenset()
    refresh_numbered_prefix = False
    if text_policy and receipts is not None:
        retained_pages = await asyncio.to_thread(
            retained_saved_text_pages, receipts, sources, prefix_sources=prior_sources, prefix_text=prefix,
        )
        if any(tool.name == SAVED_TEXT_READ_TOOL for tool in options.get("tools") or ()):
            matched_reads = await asyncio.to_thread(match_saved_text_reads, receipts, sources)
            earlier_reads = {entry["source"]: entry for entry in (current or {}).get("saved_text_reads", ())}
        if (worker and checkout is None and (numbered_bytes := policy.get("numbered_read_bytes"))
                and isinstance(text_reader, SavedTextReader) and text_reader.allowed("read_file_lines", None)):
            numbered_feedback, refresh_numbered_prefix = await asyncio.to_thread(
                retained_numbered_feedback, receipts, covered, text_reader.allowed, numbered_bytes,
                policy["numbered_page_bytes"], prefix_ids=base.source_message_ids if base else (), prefix_text=prefix,
            )
    prefix_reads = list(earlier_reads.values()) if base and current and base == _handoff(current) else []
    digest = history_handoff_digest(covered)
    commands = None
    if not worker and saved_commands_enabled(policy):
        commands = []
        if receipts is not None and any(tool.name == SAVED_COMMAND_TOOL for tool in options.get("tools") or ()):
            commands = await asyncio.to_thread(saved_command_roster, receipts, sources, digest)
    check_annotation = None
    if commands:
        from wairu.sessions.required_check import required_check_annotation

        check_annotation = await asyncio.to_thread(required_check_annotation, receipts, commands)
    byte_policy = "bytes" in watermarks
    line_formats = (False,)
    if "rolling_read_evidence" in policy:
        # Byte pressure must keep the coordinates workers use to reopen large pages.
        line_formats = (True,) if worker and byte_policy else (True, False)
    excerpt_sizes = ((96, 192), (32, 64), (8, 16), (0, 0)) if retrying or byte_policy or tokenizer_reserve is not None else ((96, 192),)
    alias_repeats = not worker and byte_policy
    candidate_measurements = {}
    footer_bytes = len(research_footer.encode())
    rebuilt_retained_pages = None
    rebuilt_matched_reads = None

    def fits_prompt(decision):
        return prompt_limit is None or decision["after_tokens"] <= prompt_limit

    def prefer(candidate, previous):
        if previous is None:
            return True
        if (candidate["after_tokens"] != previous["after_tokens"]
                and not (fits_prompt(candidate) and fits_prompt(previous))):
            return candidate["after_tokens"] < previous["after_tokens"]
        return byte_policy and reactive_step is None and candidate["after_bytes"] < previous["after_bytes"]

    async def attempt(alias_repeated_user_text, omit_tool_roles=False, archive=False, sizes=None, budget=None,
                      refresh_prefix=False, retain_numbered=True, shorten_archived=False, reuse_shorter=False):
        nonlocal rebuilt_retained_pages, rebuilt_matched_reads
        declined = "compaction_unavailable"
        fallback = None
        retained = retained_pages
        reopened = matched_reads
        if refresh_prefix:
            candidate_prefix, inherited, selected, earlier_sources, pages = "", [], covered, (), covered_pages
            if policy.get("coalesce_saved_text_pages") and receipts is not None:
                if rebuilt_retained_pages is None:
                    rebuilt_retained_pages = await asyncio.to_thread(retained_saved_text_pages, receipts, covered)
                retained = rebuilt_retained_pages
            if ((numbered_feedback or refresh_numbered_prefix) and receipts is not None
                    and any(tool.name == SAVED_TEXT_READ_TOOL for tool in tools or ())):
                if rebuilt_matched_reads is None:
                    rebuilt_matched_reads = await asyncio.to_thread(match_saved_text_reads, receipts, covered)
                reopened = rebuilt_matched_reads
        else:
            candidate_prefix, inherited, selected, earlier_sources, pages = prefix, prefix_reads, sources, prior_sources, exact_pages
        if shorten_archived:
            if len(retained) < 2:
                return None, declined
            largest = max((message for message in selected if message.id in retained),
                          key=lambda message: len(message.content.encode()))
            retained = retained - {largest.id}
            if reuse_shorter:
                shorter = await asyncio.to_thread(shorter_saved_numbered_page, receipts, selected,
                                                  largest.id, retained, text_reader.allowed)
                if shorter is None:
                    return None, declined
                retained = retained | {shorter}
        if archive and worker and pages and protected_reads:
            pages = {source: page for source, page in pages.items() if source not in protected_reads}
        # The archive rendering ignores optional excerpt sizes, so it is tried
        # once instead of repeating equivalent archive candidates.
        for (head_chars, tail_chars), line_evidence in product(sizes or excerpt_sizes, line_formats):
            text_roster = list(inherited)
            for message in selected:
                if entry := earlier_reads.get(message.id):
                    text_roster.append(entry)
                elif ((entry := reopened.get(message.id)) and len(message.content) > head_chars + tail_chars
                      and (not worker or message.id not in (pages or ()))
                      and (not retain_numbered or message.id not in numbered_feedback)):
                    text_roster.append(entry)
            text_roster = text_roster[-MAX_SAVED_TEXT_READS:]
            text_refs = {entry["source"]: entry["ref"] for entry in text_roster}
            try:
                earlier_text = saved_text_prefix(candidate_prefix, text_refs) if text_policy else candidate_prefix
                text, excerpts = await asyncio.to_thread(
                    _archive_extract if archive else _literal_extract, selected,
                    (MAX_HANDOFF_BYTES if budget is None else budget) - len(earlier_text.encode()) - footer_bytes,
                    head_chars=head_chars, tail_chars=tail_chars, native_calls=True, worker_evidence=worker, line_evidence=line_evidence,
                    worktree_read_pages=pages,
                    required_read_excerpts=protected_reads,
                    coalesce_worktree_history=coalesce and not (archive and worker),
                    prior_sources=earlier_sources,
                    alias_repeated_user_text=alias_repeated_user_text or (archive and worker and coalesce),
                    omit_tool_roles=omit_tool_roles,
                    saved_text_refs=text_refs,
                    exact_tool_feedback=(retained | frozenset(protected_reads or ()) if archive and worker else retained),
                    exact_numbered_feedback=numbered_feedback if retain_numbered else frozenset(),
                    saved_command_refs={entry["source"]: entry["ref"] for entry in commands or ()},
                    required_check=check_annotation,
                    **({"archive_notice": WORKTREE_ARCHIVE_NOTICE} if archive and worker else {}),
                )
                cut = {"source_ids": ids, "source_digest": digest, "text": earlier_text + text + research_footer}
                if reference_bytes:
                    cut["research_references"] = reference_count
                if worker:
                    cut["retain_assignment"] = retain_assignment
                if pages is not None:
                    cut["exact_read_pages"] = sum("numbered_read" in row for row in excerpts)
                if retired_reads:
                    cut["retired_read_sources"] = retired_reads
                if "required_read_excerpt_bytes" in policy:
                    from wairu.sessions.swarm_evidence import required_excerpt_size

                    count, size = required_excerpt_size(cut["text"])
                    if size > policy["required_read_excerpt_bytes"]:
                        return None, "compaction_unavailable"
                    cut["required_read_rows"] = count
                if text_policy:
                    cut["saved_text_reads"] = text_roster
                if commands is not None:
                    cut["saved_commands"] = commands
                if interactive:
                    cut["task_id"] = messages[task_index].id
                    _, candidate = resolve_history_handoffs(session, prior, _handoff(cut))
                else:
                    candidate = resolve_history_handoff(session, _handoff(cut))
            except (ValueError, ContextError):
                continue
            # The source interval and pending exchange are fixed during this
            # comparison. Some rendering variants produce identical text.
            after = candidate_measurements.get(cut["text"])
            if after is None:
                prepared_guidance = await saved_text_request_guidance(text_reader, tools, cut, guidance_bytes, after_guidance)
                after = await measures(_project_replay(messages, prior_range, candidate), prepared_guidance)
                candidate_measurements[cut["text"]] = after
            reduced = (after["tokens"] < before["tokens"] and after["bytes"] < before["bytes"] if retrying else
                       _reduces_pressure(before, after, watermarks, refresh=bool(retired_reads), reported=reported))
            if reduced:
                decision = {**cut, "outcome": "compacted", **observation,
                            **{f"after_{unit}": count for unit, count in after.items()}}
                if fits_prompt(decision) and (
                    not byte_policy or all(after[unit] < bound for unit, bound in watermarks.items())
                ):
                    return decision, declined
                # Keep the best reduction while trying to fit the serving window.
                if prefer(decision, fallback):
                    fallback = decision
            declined = "no_reduction"
        return fallback, declined

    refresh = same_interval or bool(retired_reads)
    decision, declined = await attempt(False, refresh_prefix=refresh or refresh_numbered_prefix)
    if numbered_feedback and (decision is None or not fits_prompt(decision)):
        # Free space for a recent exact read while keeping earlier archive evidence available.
        focused = None
        if policy.get("reuse_shorter_saved_pages"):
            focused, reason = await attempt(False, refresh_prefix=refresh or refresh_numbered_prefix,
                                            shorten_archived=True, reuse_shorter=True)
        if focused is None or not fits_prompt(focused):
            focused, reason = await attempt(False, refresh_prefix=refresh or refresh_numbered_prefix,
                                            shorten_archived=True)
        if focused is not None and prefer(focused, decision):
            decision, declined = focused, reason
    if decision is None and retrying and base and not (same_interval or retired_reads):
        decision, declined = await attempt(False, refresh_prefix=True)
    remaining_pressure = decision["after_tokens"] if decision else before["tokens"]
    if worker and prompt_limit is not None and remaining_pressure > prompt_limit:
        # An inherited handoff can take most of a slot after several worker
        # iterations. Re-render its bound occurrences with shorter optional
        # excerpts while keeping exact user instructions and current feedback.
        if refreshed := (await attempt(False, sizes=((8, 16), (0, 0)), refresh_prefix=True))[0]:
            if prefer(refreshed, decision):
                decision = refreshed
    if decision is None and alias_repeats:
        # Repeated exact user text can keep the literal handoff over the hard cap.
        # Retry by aliasing later occurrences to an earlier one with the same text.
        decision, declined = await attempt(True)
    if decision is None and alias_repeats:
        # Final byte-cap fallback: native tool-result rows with result_for imply
        # the tool role, so the repeated "role" field may be omitted entirely.
        decision, declined = await attempt(True, omit_tool_roles=True)
    if ((decision is None or not fits_prompt(decision)) and worker
            and reactive_step is None and policy.get("worktree_archive_overflow")):
        # An opening handoff can leave too little space to append any exact
        # page. Rebuild over the same bound prefix and newly settled exchanges.
        for budget in (MAX_HANDOFF_BYTES, MAX_HANDOFF_BYTES // 2):
            archived, declined = await attempt(
                False, archive=True, sizes=excerpt_sizes[:1], budget=budget, refresh_prefix=True,
            )
            if archived is not None and prefer(archived, decision):
                decision = archived
            if decision is not None and fits_prompt(decision):
                break
    if numbered_feedback and (decision is None or not fits_prompt(decision)):
        for archive in (False, True) if policy.get("worktree_archive_overflow") else (False,):
            fallback, reason = await attempt(False, archive=archive, refresh_prefix=refresh or archive,
                                             retain_numbered=False)
            if fallback is not None and prefer(fallback, decision):
                decision, declined = fallback, reason
            if decision is not None and fits_prompt(decision):
                break
    if (decision is None and byte_policy and not interactive and not worker
            and reactive_step is None and declined == "compaction_unavailable"):
        # Rolling archive fallback for ordinary headless byte-watermark
        # preparation: every literal variant refused the long
        # eligible range on size, so quote a bounded rendering of complete
        # native exchange groups while the full occurrence interval stays bound.
        decision, declined = await attempt(False, archive=True, sizes=excerpt_sizes[:1])
        if decision is None and reactive_step is None:
            # A cap-filling archive rendering can still fail the established
            # byte reduction check. Keep one smaller bounded archive candidate
            # with a static derived text budget instead of a greedy shrink
            # loop; it preserves distinct user text, the commanded verifier
            # evidence and the full bound source interval.
            decision, declined = await attempt(False, archive=True, sizes=excerpt_sizes[:1],
                                               budget=MAX_HANDOFF_BYTES // 2)
    if decision is not None:
        return decision
    return {"outcome": declined, **observation} if diagnose_skip else None


def _measured_extras(options):
    """Measure the staged projection that will reach the provider."""
    extras = options.get("extra_messages") or ()
    replacements = {item.message_id: item.text for item in options.get("required_staged_tool_result_projections") or ()}
    if not replacements:
        return extras
    return [message.model_copy(update={"content": replacements[message.id], "tokens": None})
            if message.id in replacements else message for message in extras]


def _rolling_request_messages(history, feedback, request, guidance):
    from llmcore.models import Message, Role

    query = f"{guidance}\n\n{request}" if guidance else request
    return [*history, *feedback, Message(role=Role.USER, content=query)]


def _project_replay(messages, prior, active):
    if active:
        messages = [*messages[:active.start], active.message, *messages[active.end:]]
    if prior:
        messages = [*messages[:prior.start], prior.message, *messages[prior.end:]]
    return messages


def _interactive_task_index(messages, opened):
    from wairu.sessions.coding_archive import verified_prefix
    from wairu.sessions.coding_receipts import UnsettledTurn

    try:
        prefix = verified_prefix(messages, opened)
    except ValueError as exc:
        raise UnsettledTurn("history_changed", "The admitted pre-turn history changed before rolling compaction") from exc
    first_reply = next((index for index in range(len(prefix), len(messages))
                        if messages[index].role == "assistant"), len(prefix))
    index = first_reply - 1
    if index < len(prefix) or messages[index].role != "user" or messages[index].content != opened["prompt"]:
        raise UnsettledTurn("history_changed", "The saved first model step does not identify the admitted task")
    return index
