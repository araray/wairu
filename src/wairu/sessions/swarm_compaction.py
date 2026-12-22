"""Owner admission for scheduled worker history compaction."""

from __future__ import annotations

import re
from inspect import signature
from collections.abc import Mapping

from wairu.sessions.automatic_compaction import compaction_policy
from wairu.sessions.headless_compaction import (
    DEFAULT_ROLLING_TOKENIZER_TIMEOUT_MS, ROLLING_READ_EVIDENCE, WORKTREE_ROLLING_READ_EVIDENCE,
)
from wairu.sessions.prior_live_sources import MAX_PRIOR_TURNS, WORKTREE_PRIOR_LIVE_TURNS, prior_live_turn_limit
from wairu.sessions.saved_text_reads import DEFAULT_SAVED_TEXT_GUIDANCE_BYTES, MAX_SAVED_TEXT_GUIDANCE_BYTES
from wairu.sessions.summary_live_sources import live_limits, valid_live_limits
from wairu.sessions.worktree_read_context import (
    BATCHED_WORKTREE_HISTORY,
    COALESCED_WORKTREE_HISTORY,
    SHARED_BATCH_CURSOR_HISTORY,
)

HISTORICAL_EVIDENCE = 1
WORKTREE_CONTINUATION_EVIDENCE = 1
WORKTREE_LIVE_LIMITS = "worktree_live_source_limits"
WORKTREE_LIVE_GREP = "worktree_live_grep"
WORKTREE_LIVE_STAGED = "worktree_live_staged_sources"
WORKTREE_VERIFY_RETRY_SOURCES = "worktree_verify_retry_source_revisions"
WORKTREE_LIVE_SETTINGS = frozenset({
    "worktree_live_max_bytes", "worktree_live_max_paths", WORKTREE_LIVE_GREP, WORKTREE_PRIOR_LIVE_TURNS,
    WORKTREE_LIVE_STAGED, WORKTREE_VERIFY_RETRY_SOURCES,
})
DEFAULT_CONTINUATION_TOKENS = 6000
DEFAULT_WORKTREE_ROLLING_TOKENS = 24000
DEFAULT_WORKTREE_CONTINUATION_PAGE_BYTES = 8192
DEFAULT_WORKTREE_CONTINUATION_HANDOFF_BYTES = 16384
DEFAULT_ROLLING_NUMBERED_READ_BYTES = 4096
DEFAULT_ROLLING_NUMBERED_PAGE_BYTES = 1536
DEFAULT_OPENING_FIT_ATTEMPTS = 3
MAX_OPENING_FIT_ATTEMPTS = 8
_ROLLING_WATERMARKS = {"rolling_threshold_tokens", "rolling_threshold_bytes"}


def _base_policy(settings):
    policy = compaction_policy(settings, section="swarm_compaction")
    direct_window = settings.get("direct_input_window_preflight", False)
    if type(direct_window) is not bool or (direct_window and not (policy and policy.get("reactive"))):
        raise ValueError("wairu.swarm_compaction.direct_input_window_preflight requires a boolean and reactive compaction")
    if direct_window:
        policy["direct_input_window_preflight"] = True
    for setting, unit in (("rolling_threshold_tokens", "token"), ("rolling_threshold_bytes", "byte"),
                          ("continuation_threshold_tokens", "token")):
        if setting in settings:
            threshold = settings[setting]
            if setting == "continuation_threshold_tokens" and threshold is False:
                continue
            if policy is None or type(threshold) is not int or not 0 < threshold < 2**53:
                raise ValueError(f"{setting} needs a swarm automatic compaction mode and a positive {unit} threshold")
            policy[setting] = threshold
    reopen = settings.get("rolling_reopen_text_reads", False)
    if type(reopen) is not bool or (reopen and (policy is None or not _ROLLING_WATERMARKS & policy.keys())):
        raise ValueError("rolling_reopen_text_reads requires a boolean and an enabled Swarm rolling threshold")
    if reopen:
        policy["rolling_reopen_text_reads"] = True
    recall = settings.get("recall_source_reads", False)
    if type(recall) is not bool or (recall and policy is None):
        raise ValueError("recall_source_reads requires a boolean and a Swarm compaction mode")
    if recall:
        policy["recall_source_reads"] = True
    recall_search = settings.get("recall_search_hits", False)
    if type(recall_search) is not bool or (recall_search and policy is None):
        raise ValueError("recall_search_hits requires a boolean and a Swarm compaction mode")
    if recall_search:
        policy["recall_search_hits"] = True
    reopen_batches = settings.get("rolling_reopen_batch_reads", False)
    if type(reopen_batches) is not bool or (reopen_batches and not reopen):
        raise ValueError("rolling_reopen_batch_reads requires a boolean and rolling_reopen_text_reads")
    if reopen_batches:
        policy["rolling_reopen_batch_reads"] = True
    guidance_bytes = settings.get("rolling_saved_text_guidance_bytes", 0)
    if type(guidance_bytes) is not int or not 0 <= guidance_bytes <= MAX_SAVED_TEXT_GUIDANCE_BYTES or (
        guidance_bytes and not reopen
    ):
        raise ValueError(f"rolling_saved_text_guidance_bytes requires a byte limit from 0 to {MAX_SAVED_TEXT_GUIDANCE_BYTES} "
                         "and rolling_reopen_text_reads")
    if guidance_bytes:
        policy["rolling_saved_text_guidance_bytes"] = guidance_bytes
    coalesce_saved_text = settings.get("rolling_coalesce_saved_text_pages", False)
    if type(coalesce_saved_text) is not bool or (coalesce_saved_text and not reopen):
        raise ValueError("rolling_coalesce_saved_text_pages requires a boolean and rolling_reopen_text_reads")
    if coalesce_saved_text:
        policy["rolling_coalesce_saved_text_pages"] = True
    address_hints = settings.get("rolling_saved_text_address_hints", False)
    if type(address_hints) is not bool or (address_hints and not reopen):
        raise ValueError("rolling_saved_text_address_hints requires a boolean and rolling_reopen_text_reads")
    if address_hints:
        policy["rolling_saved_text_address_hints"] = True
    shorter_pages = settings.get("rolling_reuse_shorter_saved_pages", False)
    if type(shorter_pages) is not bool or (shorter_pages and not reopen):
        raise ValueError("rolling_reuse_shorter_saved_pages requires a boolean and rolling_reopen_text_reads")
    if shorter_pages:
        policy["rolling_reuse_shorter_saved_pages"] = True
    if {"rolling_numbered_read_bytes", "rolling_numbered_page_bytes"} & settings.keys():
        from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

        numbered_bytes = settings.get("rolling_numbered_read_bytes", 0)
        if (type(numbered_bytes) is not int or not 0 <= numbered_bytes <= MAX_HANDOFF_BYTES
                or (numbered_bytes and not reopen)):
            raise ValueError("rolling_numbered_read_bytes requires a nonnegative handoff byte allowance and rolling_reopen_text_reads")
        default_page = min(numbered_bytes or DEFAULT_ROLLING_NUMBERED_PAGE_BYTES, DEFAULT_ROLLING_NUMBERED_PAGE_BYTES)
        page_bytes = settings.get("rolling_numbered_page_bytes", default_page)
        if (type(page_bytes) is not int or not 0 < page_bytes <= MAX_HANDOFF_BYTES
                or (numbered_bytes and page_bytes > numbered_bytes)):
            raise ValueError("rolling_numbered_page_bytes must be positive and fit the numbered read allowance")
        if numbered_bytes:
            policy.update(rolling_numbered_read_bytes=numbered_bytes, rolling_numbered_page_bytes=page_bytes)
    batch_pages = settings.get("rolling_reopen_batch_pages", False)
    if type(batch_pages) is not bool or (batch_pages and not reopen_batches):
        raise ValueError("rolling_reopen_batch_pages requires a boolean and rolling_reopen_batch_reads")
    if batch_pages:
        policy["rolling_reopen_batch_pages"] = True
    partial_batches = settings.get("rolling_reopen_partial_batches", False)
    if type(partial_batches) is not bool or (partial_batches and not batch_pages):
        raise ValueError("rolling_reopen_partial_batches requires a boolean and rolling_reopen_batch_pages")
    if partial_batches:
        policy["rolling_reopen_partial_batches"] = True
    batch_bytes = settings.get("rolling_reopen_batch_bytes", False)
    if type(batch_bytes) is not bool or (batch_bytes and not partial_batches):
        raise ValueError("rolling_reopen_batch_bytes requires a boolean and rolling_reopen_partial_batches")
    if batch_bytes:
        policy["rolling_reopen_batch_bytes"] = True
    match_sources = settings.get("rolling_reopen_batch_match_sources", False)
    if type(match_sources) is not bool or (match_sources and not batch_bytes):
        raise ValueError("rolling_reopen_batch_match_sources requires a boolean and rolling_reopen_batch_bytes")
    if match_sources:
        policy["rolling_reopen_batch_match_sources"] = True
    reuse = settings.get("reuse_required_source_feedback", False)
    if type(reuse) is not bool or (reuse and (policy is None or policy["auto"] != "literal")):
        raise ValueError("reuse_required_source_feedback requires literal Swarm compaction and a boolean")
    if reuse:
        policy["reuse_required_source_feedback"] = True
    if "research_reference_bytes" in settings:
        from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

        allowance = settings["research_reference_bytes"]
        if type(allowance) is not int or not 0 <= allowance <= MAX_HANDOFF_BYTES:
            raise ValueError("research_reference_bytes must be a nonnegative handoff byte allowance")
        if allowance:
            if policy is None:
                raise ValueError("research_reference_bytes requires automatic Swarm compaction")
            policy["research_reference_bytes"] = allowance
    for setting, minimum in (("required_read_excerpt_bytes", 1), ("worktree_continuation_page_bytes", 0)):
        if setting not in settings:
            continue
        from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

        limit = settings[setting]
        if policy is None or policy["auto"] != "literal" or type(limit) is not int or not minimum <= limit <= MAX_HANDOFF_BYTES:
            raise ValueError(f"Invalid {setting} byte allowance for literal Swarm compaction")
        if limit:
            policy[setting] = limit
    focus_all = settings.get("worktree_focus_all_diagnostics", False)
    if type(focus_all) is not bool or (focus_all and not (policy and policy.get("worktree_continuation_page_bytes"))):
        raise ValueError("worktree_focus_all_diagnostics requires a boolean and a positive worktree page allowance")
    if focus_all:
        policy["worktree_focus_all_diagnostics"] = True
    retire_stale = settings.get("worktree_retire_stale_sources", False)
    if type(retire_stale) is not bool or (retire_stale and not (policy and policy["auto"] == "literal")):
        raise ValueError("worktree_retire_stale_sources requires literal Swarm compaction and a boolean")
    if retire_stale:
        policy["worktree_retire_stale_sources"] = True
    for stage in ("opening", "rolling"):
        key = f"{stage}_tokenizer"
        if key in settings:
            tokenizer = settings[key]
            if tokenizer not in ("local", "provider") or policy is None:
                raise ValueError(f"{key} needs automatic Swarm compaction and must be 'local' or 'provider'")
            if stage == "rolling" and not _ROLLING_WATERMARKS & policy.keys():
                raise ValueError("rolling_tokenizer needs a Swarm rolling threshold")
            if stage == "rolling" and tokenizer == "provider" and "rolling_threshold_tokens" not in policy:
                raise ValueError("Provider rolling tokenization needs a Swarm rolling token threshold")
            policy[key] = tokenizer
        timeout_key = f"{key}_timeout_ms"
        if timeout_key in settings:
            timeout = settings[timeout_key]
            if (policy is None or policy.get(key) != "provider"
                    or type(timeout) is not int or not 0 < timeout <= 2**31 - 1):
                raise ValueError(f"{timeout_key} needs a provider tokenizer and a positive millisecond limit")
            policy[timeout_key] = timeout
    if "rolling_tokenizer_offload_feedback" in settings:
        offload = settings["rolling_tokenizer_offload_feedback"]
        if type(offload) is not bool or policy is None or policy.get("rolling_tokenizer") != "provider":
            raise ValueError("rolling_tokenizer_offload_feedback needs a boolean and a provider rolling tokenizer")
        policy["rolling_tokenizer_offload_feedback"] = offload
    if "rolling_on_reported_pressure" in settings:
        reported = settings["rolling_on_reported_pressure"]
        if type(reported) is not bool or policy is None or "rolling_threshold_tokens" not in policy:
            raise ValueError("rolling_on_reported_pressure needs a boolean and a Swarm rolling token threshold")
        policy["rolling_on_reported_pressure"] = reported
    if "minimum_keep_recent" in settings:
        minimum = settings["minimum_keep_recent"]
        if (policy is None or policy.get("rolling_tokenizer") != "provider"
                or type(minimum) is not int or not 1 <= minimum <= policy["keep_recent"]):
            raise ValueError("minimum_keep_recent needs a provider tokenizer and a value from 1 through keep_recent")
        policy["minimum_keep_recent"] = minimum
    if policy and (policy.get("retry_target") or policy.get("feedback_retry")
                   or {"max_request_images", "max_encoded_image_bytes"} & policy.keys()):
        raise ValueError("Worker context retries use the recorded route and a literal history cut")
    if policy and policy["auto"] == "model" and not policy.get("summary_budget"):
        raise ValueError("Swarm model compaction needs an explicit summary budget")
    if "worktree_archive_overflow" in settings:
        archive = settings["worktree_archive_overflow"]
        if type(archive) is not bool or policy is None or policy["auto"] != "literal":
            raise ValueError("worktree_archive_overflow requires literal Swarm compaction and a boolean")
        if archive:
            policy["worktree_archive_overflow"] = True
    if "worktree_continuation_handoff_bytes" in settings:
        from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

        limit = settings["worktree_continuation_handoff_bytes"]
        pages = (policy or {}).get("worktree_continuation_page_bytes")
        if (not pages or not settings.get("worktree_archive_overflow", True) or type(limit) is not int
                or (limit != 0 and not pages <= limit <= MAX_HANDOFF_BYTES)):
            raise ValueError("worktree_continuation_handoff_bytes needs literal worktree archival "
                             "and must be zero or between the page allowance and handoff maximum")
        policy["worktree_continuation_handoff_bytes"] = limit
    if "opening_fit_attempts" in settings:
        attempts = settings["opening_fit_attempts"]
        if (policy is None or policy["auto"] != "literal" or policy.get("opening_tokenizer") != "provider"
                or not settings.get("worktree_archive_overflow", True)
                or type(attempts) is not int or not 0 <= attempts <= MAX_OPENING_FIT_ATTEMPTS):
            raise ValueError(
                "opening_fit_attempts needs literal Swarm archival, a provider opening tokenizer, "
                f"and a value from 0 to {MAX_OPENING_FIT_ATTEMPTS}"
            )
        policy["opening_fit_attempts"] = attempts
    return policy


def worker_compaction_policy(settings):
    prior_turns = prior_live_turn_limit(settings, worktree=True)
    live_grep = settings.get(WORKTREE_LIVE_GREP, True)
    if type(live_grep) is not bool:
        raise ValueError(f"wairu.swarm_compaction.{WORKTREE_LIVE_GREP} must be a boolean")
    live_staged = settings.get(WORKTREE_LIVE_STAGED, True)
    if type(live_staged) is not bool:
        raise ValueError(f"wairu.swarm_compaction.{WORKTREE_LIVE_STAGED} must be a boolean")
    verify_retry_sources = settings.get(WORKTREE_VERIFY_RETRY_SOURCES, True)
    if type(verify_retry_sources) is not bool:
        raise ValueError(f"wairu.swarm_compaction.{WORKTREE_VERIFY_RETRY_SOURCES} must be a boolean")
    if settings.get("worktree_continuation_page_bytes") and "worktree_focus_all_diagnostics" not in settings:
        settings = {**settings, "worktree_focus_all_diagnostics": True}
    if settings.get("rolling_tokenizer") == "provider" and "opening_tokenizer" not in settings:
        settings = {**settings, "opening_tokenizer": "provider"}
    if settings.get("auto") == "literal" and "reuse_required_source_feedback" not in settings:
        settings = {**settings, "reuse_required_source_feedback": True}
    if settings.get("auto") == "literal" and "worktree_retire_stale_sources" not in settings:
        settings = {**settings, "worktree_retire_stale_sources": True}
    if settings.get("rolling_reopen_batch_reads") is True and "rolling_reopen_batch_pages" not in settings:
        settings = {**settings, "rolling_reopen_batch_pages": True}
    if settings.get("rolling_reopen_batch_pages") is True and "rolling_reopen_partial_batches" not in settings:
        settings = {**settings, "rolling_reopen_partial_batches": True}
    if settings.get("rolling_reopen_partial_batches") is True and "rolling_reopen_batch_bytes" not in settings:
        settings = {**settings, "rolling_reopen_batch_bytes": True}
    if settings.get("rolling_reopen_batch_bytes") is True and "rolling_reopen_batch_match_sources" not in settings:
        settings = {**settings, "rolling_reopen_batch_match_sources": True}
    if settings.get("rolling_reopen_text_reads") is True and "rolling_saved_text_guidance_bytes" not in settings:
        settings = {**settings, "rolling_saved_text_guidance_bytes": DEFAULT_SAVED_TEXT_GUIDANCE_BYTES}
    if settings.get("rolling_reopen_text_reads") is True and "rolling_coalesce_saved_text_pages" not in settings:
        settings = {**settings, "rolling_coalesce_saved_text_pages": True}
    if settings.get("rolling_reopen_text_reads") is True and "rolling_saved_text_address_hints" not in settings:
        settings = {**settings, "rolling_saved_text_address_hints": True}
    if settings.get("rolling_reopen_text_reads") is True and "rolling_reuse_shorter_saved_pages" not in settings:
        settings = {**settings, "rolling_reuse_shorter_saved_pages": True}
    if settings.get("rolling_reopen_text_reads") is True and "rolling_numbered_read_bytes" not in settings:
        settings = {**settings, "rolling_numbered_read_bytes": DEFAULT_ROLLING_NUMBERED_READ_BYTES}
    policy = _base_policy(settings)
    share_cursors = settings.get("worktree_coalesce_batch_cursors", True)
    if type(share_cursors) is not bool or (
        "worktree_coalesce_batch_cursors" in settings and not (policy and policy.get("worktree_continuation_page_bytes"))
    ):
        raise ValueError("worktree_coalesce_batch_cursors requires a boolean and a positive worktree page allowance")
    if policy is None:
        return None
    if policy.get("rolling_tokenizer") == "provider":
        policy.setdefault("rolling_tokenizer_timeout_ms", DEFAULT_ROLLING_TOKENIZER_TIMEOUT_MS)
        policy.setdefault("rolling_tokenizer_offload_feedback", True)
    if policy.get("opening_tokenizer") == "provider":
        policy.setdefault("opening_tokenizer_timeout_ms", DEFAULT_ROLLING_TOKENIZER_TIMEOUT_MS)
    if _ROLLING_WATERMARKS & policy.keys() or policy.get("reactive"):
        policy["rolling_read_evidence"] = WORKTREE_ROLLING_READ_EVIDENCE
    if policy["auto"] == "literal" and settings.get("worktree_archive_overflow", True):
        policy["worktree_archive_overflow"] = True
        if policy.get("opening_tokenizer") == "provider":
            policy.setdefault("opening_fit_attempts", DEFAULT_OPENING_FIT_ATTEMPTS)
        if pages := policy.get("worktree_continuation_page_bytes"):
            policy.setdefault("worktree_continuation_handoff_bytes", max(DEFAULT_WORKTREE_CONTINUATION_HANDOFF_BYTES, pages))
    continuation = COALESCED_WORKTREE_HISTORY if policy["auto"] == "literal" else WORKTREE_CONTINUATION_EVIDENCE
    if "worktree_continuation_page_bytes" in policy:
        continuation = SHARED_BATCH_CURSOR_HISTORY if share_cursors else BATCHED_WORKTREE_HISTORY
    if policy.get("reuse_required_source_feedback"):
        from wairu.sessions.swarm_feedback_reuse import PARTIAL_PAGE_REUSE

        policy["source_feedback_reuse_version"] = PARTIAL_PAGE_REUSE
    if policy.get("worktree_retire_stale_sources") and (limits := live_limits(
        settings, scope="worktree", section="wairu.swarm_compaction",
    )):
        policy[WORKTREE_LIVE_LIMITS] = limits
        if prior_turns:
            policy[WORKTREE_PRIOR_LIVE_TURNS] = prior_turns
        if live_grep:
            policy[WORKTREE_LIVE_GREP] = True
        if live_staged:
            policy[WORKTREE_LIVE_STAGED] = True
        if verify_retry_sources:
            policy[WORKTREE_VERIFY_RETRY_SOURCES] = True
    return {**policy, "history_evidence": HISTORICAL_EVIDENCE, "worktree_continuation_evidence": continuation}


def default_worker_compaction_policy(client, *, worktree=False, routes=(), source_settings=None):
    from wairu.sessions.coding_handoff import supports_handoff

    if not supports_handoff(client):
        return None
    settings = {"auto": "literal", "keep_recent": 1, "continuation_threshold_tokens": DEFAULT_CONTINUATION_TOKENS}
    if worktree:
        settings.update({key: value for key, value in (source_settings or {}).items() if key in WORKTREE_LIVE_SETTINGS})
        settings["rolling_threshold_tokens"] = DEFAULT_WORKTREE_ROLLING_TOKENS
        settings["rolling_on_reported_pressure"] = True
        settings["worktree_continuation_page_bytes"] = DEFAULT_WORKTREE_CONTINUATION_PAGE_BYTES
        if routes and all(_uses_opted_in_tokenizer(client, route) for route in routes):
            settings["rolling_tokenizer"] = "provider"
    else:
        settings["worktree_live_max_paths"] = 0
    return worker_compaction_policy(settings)


def _uses_opted_in_tokenizer(client, route):
    from wairu.sessions.swarm_routes import MemberRoute, split_worker_route

    if not isinstance(route, MemberRoute) or not route.instance or not route.destination_revision:
        return False
    _, _, effort = split_worker_route(route.grant)
    if effort is not None:
        return False
    providers = (getattr(client, "config", None) or {}).get("providers", {})
    settings = providers.get(route.instance) if isinstance(providers, Mapping) else None
    return (isinstance(settings, Mapping) and settings.get("rendered_chat_tokenizer") is True
            and callable(getattr(client.get_provider(route.instance), "count_rendered_chat_tokens", None)))


def validate_worker_compaction_policy(policy):
    if not isinstance(policy, dict):
        raise ValueError("Invalid recorded swarm compaction policy")
    base = dict(policy)
    for flag in (WORKTREE_LIVE_GREP, WORKTREE_LIVE_STAGED, WORKTREE_VERIFY_RETRY_SOURCES):
        if flag in base and (base.pop(flag) is not True or WORKTREE_LIVE_LIMITS not in base):
            raise ValueError(f"Invalid recorded {flag} policy")
    if WORKTREE_PRIOR_LIVE_TURNS in base:
        prior_turns = base.pop(WORKTREE_PRIOR_LIVE_TURNS)
        if WORKTREE_LIVE_LIMITS not in base or type(prior_turns) is not int or not 0 < prior_turns <= MAX_PRIOR_TURNS:
            raise ValueError("Invalid recorded worktree prior-source policy")
    if WORKTREE_LIVE_LIMITS in base:
        limits = base.pop(WORKTREE_LIVE_LIMITS)
        if base.get("worktree_retire_stale_sources") is not True or not valid_live_limits(limits):
            raise ValueError("Invalid recorded worktree live-source policy")
    if "source_feedback_reuse_version" in base:
        from wairu.sessions.swarm_feedback_reuse import PARTIAL_PAGE_REUSE

        reuse_version = base.pop("source_feedback_reuse_version")
        if type(reuse_version) is not int or reuse_version != PARTIAL_PAGE_REUSE or base.get(
            "reuse_required_source_feedback"
        ) is not True:
            raise ValueError("Invalid recorded source feedback reuse version")
    if "context_reserves" in base:
        reserves = base.pop("context_reserves")
        if (not _pins_context_reserves(base) or not isinstance(reserves, dict)
                or reserves.keys() != {"reserved_response_tokens", "safety_margin_tokens"}
                or any(type(value) is not int or not 0 <= value < 2**53 for value in reserves.values())):
            raise ValueError("Invalid recorded worker context reserves")
    version = base.pop("history_evidence", HISTORICAL_EVIDENCE)
    if "worktree_continuation_evidence" in base:
        evidence = base.pop("worktree_continuation_evidence")
        if (type(evidence) is not int
                or evidence not in (WORKTREE_CONTINUATION_EVIDENCE, COALESCED_WORKTREE_HISTORY,
                                    BATCHED_WORKTREE_HISTORY, SHARED_BATCH_CURSOR_HISTORY)
                or (evidence >= COALESCED_WORKTREE_HISTORY and base.get("auto") != "literal")
                or (evidence >= BATCHED_WORKTREE_HISTORY and not base.get("worktree_continuation_page_bytes"))):
            raise ValueError("Invalid recorded worktree continuation evidence policy")
    if "rolling_read_evidence" in base:
        read_version = base.pop("rolling_read_evidence")
        if (type(read_version) is not int or read_version not in (ROLLING_READ_EVIDENCE, WORKTREE_ROLLING_READ_EVIDENCE)
                or (not _ROLLING_WATERMARKS & base.keys() and not base.get("reactive"))):
            raise ValueError("Invalid recorded swarm rolling read policy")
    if type(version) is not int or version != HISTORICAL_EVIDENCE or _base_policy(base) != base:
        raise ValueError("Invalid recorded swarm compaction policy")
    return policy


def _pins_context_reserves(policy):
    return policy.get("direct_input_window_preflight") is True or "provider" in (
        policy.get("opening_tokenizer"), policy.get("rolling_tokenizer"),
    )


def admit_worker_compaction(client, receipt, policy):
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_handoff import supports_handoff
    from wairu.sessions.handoff_summary import resolve_summary_route

    if not supports_handoff(client):
        raise ValueError("Swarm compaction requires native llmcore history preparation")
    methods = (client.chat, getattr(client, "chat_with_usage", None))
    if WORKTREE_LIVE_LIMITS in policy and any(
        "tool_result_projections" not in signature(method).parameters for method in methods if method is not None
    ):
        policy = {key: value for key, value in policy.items()
                  if key not in (WORKTREE_LIVE_LIMITS, WORKTREE_LIVE_GREP, WORKTREE_LIVE_STAGED,
                                 WORKTREE_PRIOR_LIVE_TURNS, WORKTREE_VERIFY_RETRY_SOURCES)}
    if WORKTREE_LIVE_STAGED in policy and any(
        "required_staged_tool_result_projections" not in signature(method).parameters
        for method in methods if method is not None
    ):
        policy = {key: value for key, value in policy.items() if key != WORKTREE_LIVE_STAGED}
    if _pins_context_reserves(policy) and "context_reserves" not in policy:
        defaults = getattr(client, "default_context_reserves", None)
        if defaults is not None:
            policy = {**policy, "context_reserves": defaults.to_record()}
    admission = {"policy": policy}
    if policy["auto"] == "model":
        try:
            route, cap, _ = resolve_summary_route(client, receipt, policy["summary_route"], policy["summary_budget"])
            destination = client.preview_chat_destination(route.spec())
        except (AttributeError, LLMCoreError) as exc:
            raise ValueError("The swarm summary route cannot pin its native destination") from exc
        if destination.status != "resolved" or not destination.revision:
            raise ValueError("The swarm summary route cannot pin its native destination")
        admission["summary"] = {"target": route.spec(), "cap": cap, "destination": destination.revision}
    return validate_worker_compaction(admission)


def worker_context_reserves(opened):
    """Read the reserves admitted for an unguarded worker's context preparation."""
    if {"budget_id", "pool_name"} & opened.keys():
        return None
    return (opened.get("compaction") or {}).get("context_reserves")


def validate_worker_compaction(admission):
    from wairu.sessions.handoff_summary import OUTPUT_TOKENS

    if not isinstance(admission, dict):
        raise ValueError("Invalid swarm compaction admission")
    policy = validate_worker_compaction_policy(admission.get("policy"))
    if policy["auto"] == "literal" and set(admission) == {"policy"}:
        return admission
    summary = admission.get("summary")
    if (
        policy["auto"] != "model" or set(admission) != {"policy", "summary"}
        or not isinstance(summary, dict) or set(summary) != {"target", "cap", "destination"}
        or not isinstance(summary["target"], str) or not 0 < len(summary["target"]) <= 256
        or type(summary["cap"]) is not int or not 0 < summary["cap"] <= OUTPUT_TOKENS
        or not isinstance(summary["destination"], str) or not re.fullmatch(r"[0-9a-f]{64}", summary["destination"])
    ):
        raise ValueError("Invalid recorded swarm summary destination")
    from llmcore.routing.models import Target

    target = Target.parse(summary["target"])
    if not (target.provider and target.instance and target.model) or target.params or target.spec() != summary["target"]:
        raise ValueError("Invalid recorded swarm summary target")
    return admission
