"""Validate private adapter-input manifests and compare two recorded attempts."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque

# Catalog extensions may carry local or service-specific names.
PUBLIC_WEB_TOOLS = frozenset({
    "web_search", "web_fetch", "research_collect", "research_report", "research_quote", "research_read", "research_revalidate",
    "research_recheck_citation", "research_admit_source", "research_claim",
    "research_start", "research_job_status", "research_resume", "research_pause", "research_cancel",
    "research_report_page", "research_read_claim",
})
PUBLIC_TOOLS = frozenset({
    "read_worker_history",
    "read_file", "read_file_lines", "read_file_ranges", "read_editor_lines", "write_file",
    "patch_file", "patch_files", "edit_file", "list_dir", "glob", "grep",
    "run_command", "read_saved_command", "read_saved_text", "search_code", "index_code", "get_context", "task", "batch_task",
    "agent_council", "agent_swarm",
    "delegate_review",
    "start_terminal", "send_terminal", "signal_terminal",
    "start_managed_job", "read_managed_job", "wait_managed_job", "stop_managed_job",
    "read_managed_source", "list_managed_artifacts", "read_managed_artifact",
    "team_task_list", "team_task_update", "team_task_board", "team_task_create", "team_task_propose", "team_task_assign",
}) | PUBLIC_WEB_TOOLS
_ROLES = frozenset({"system", "developer", "user", "assistant", "tool", "other"})
_BUDGET_LABELS = {
    "max_tokens_for_model": "context window",
    "final_token_count": "prepared messages",
    "reserved_response_tokens": "reserved output",
    "available_context_tokens": "available context",
    "tool_schema_tokens": "tool schemas",
    "safety_margin_tokens": "safety margin",
}
_CAP = {"messages": 32, "tools": 16}
_HASH = re.compile(r"[a-f0-9]{32}")
_SOURCE_LABELS = {
    "system": "system instructions", "history": "conversation history", "tool_exchange": "native tool exchange",
    "staged": "staged context", "active_item": "active context item", "retrieval": "retrieved context",
    "query": "current user query", "retrieval_query": "query with retrieval",
    "compacted_history": "saved history handoff",
    "compacted_active_history": "active-turn handoff",
}
_ACTION_LABELS = {
    "history_policy": "Excluded by history policy",
    "history_budget": "Omitted by history budget",
    "late_budget": "Pruned during final budgeting",
    "item_clipped": "Clipped at item size limit",
    "orphan_result": "Removed orphan tool result",
    "request_repaired": "Repaired tool declaration",
    "history_tool_result": "Refreshed historical tool result",
    "required_staged_tool_result": "Refreshed current tool result",
    "history_handoff": "Replaced by history handoff",
    "active_history_handoff": "Replaced by active-turn handoff",
}
_HISTORY_SOURCES = frozenset({"history", "tool_exchange"})
_ACTION_SOURCES = {
    "history_policy": _HISTORY_SOURCES,
    "history_budget": _HISTORY_SOURCES,
    "history_handoff": _HISTORY_SOURCES,
    "active_history_handoff": _HISTORY_SOURCES,
    "item_clipped": {"staged", "active_item", "retrieval"},
}
_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
_HANDOFF_SOURCES = {
    "history_handoff": "compacted_history",
    "active_history_handoff": "compacted_active_history",
}
_PREPARATION_KEYS = ("preparation_v3", "preparation_v2", "preparation")
_PRESSURE_OUTCOMES = frozenset({
    "compacted", "below_watermark", "no_closed_source", "no_eligible_cut", "budget_unavailable",
    "compaction_unavailable", "no_reduction", "still_over_budget", "validated", "interrupted",
    "summary_unavailable", "timed_out", "provider_error", "input_limit_exceeded", "budget_denied",
    "no_additional_reduction", "projection_limit_exceeded", "context_refused", "budget_unconfirmed",
    "budget_admission_busy",
    "incompatible_route_request", "route_mismatch", "output_limit_exceeded", "invalid_citations_or_response",
})


def _count(value):
    return type(value) is int and 0 <= value <= 2**63 - 1


def estimate_fields(details):
    return {key: value for key in _BUDGET_LABELS if _count(value := details.get(key))}


def context_pressure_fields(body):
    """Expose compaction measurements without the saved handoff."""
    from wairu.sessions.headless_compaction import ROLLING_TOKENIZER_FALLBACK_REASONS

    fields = {
        **{key: value for key in ("outcome", "summary_outcome")
           if isinstance(value := body.get(key), str) and value in _PRESSURE_OUTCOMES},
        **({"method": body["method"]} if body.get("method") in ("local", "provider") else {}),
        **({"tokenizer_fallback": fallback} if isinstance(fallback := body.get("tokenizer_fallback"), str)
           and fallback in ROLLING_TOKENIZER_FALLBACK_REASONS else {}),
        **{key: value for key in ("before_tokens", "after_tokens", "watermark_tokens", "media_tokens", "exact_read_pages",
                                  "numbered_read_excerpts", "read_evidence_bytes", "batch_cursor_aliases",
                                  "before_bytes", "after_bytes", "watermark_bytes", "tokenizer_window", "tokenizer_reserve",
                                  "required_read_rows",
                                  "research_references", "handoff_bytes", "handoff_source_messages",
                                  "continuation_handoff_limit_bytes",
                                  "prior_provider_prompt_tokens", "opening_fit_probes")
           if _count(value := body.get(key))},
        **({"saved_text_read_count": len(reads)} if isinstance(reads := body.get("saved_text_reads"), list) else {}),
        **({"saved_command_count": len(commands)} if isinstance(commands := body.get("saved_commands"), list) else {}),
        **({"retired_read_count": len(retired)} if isinstance(retired := body.get("retired_read_sources"), list) else {}),
    }
    if isinstance(pool_budget := body.get("pool_input_budget"), dict):
        fields.update({key: value for key in ("input_limit_tokens", "message_limit_tokens")
                       if _count(value := pool_budget.get(key))})
    # Rolling cuts already retain the exact handoff on the decision itself.
    if isinstance(text := body.get("text"), str) and isinstance(sources := body.get("source_ids"), list) and sources:
        fields.update(handoff_bytes=len(text.encode()), handoff_source_messages=len(sources))
    return fields


def manifest_fields(manifest):
    if (
        len(manifest.messages) > _CAP["messages"] or len(manifest.tools) > _CAP["tools"]
        or len(manifest.estimated_budget) > len(_BUDGET_LABELS)
    ):
        raise ValueError("Oversize context manifest")
    result = validate_manifest({
        "version": 1,
        "messages": {
            "total": manifest.messages_total, "omitted": list(manifest.messages_omitted or ()),
            "blocks": [[m.position, m.role, m.identity, m.fingerprint, m.paired_request] for m in manifest.messages],
        },
        "tools": {
            "total": manifest.tools_total, "omitted": list(manifest.tools_omitted or ()),
            "blocks": [[t.position, t.label, t.identity, t.fingerprint] for t in manifest.tools],
        },
        "estimated_budget": dict(manifest.estimated_budget),
        "truncation_observed": manifest.truncation_observed,
    })
    if (preparation := getattr(manifest, "preparation", None)) is not None:
        try:
            if (
                len(preparation.source_counts) <= len(_SOURCE_LABELS)
                and len(preparation.positions) <= _CAP["messages"]
                and len(preparation.changes) <= len(_ACTION_LABELS) * len(_SOURCE_LABELS)
            ):
                validated = _validate_preparation({
                    "source_counts": dict(preparation.source_counts),
                    "positions": list(preparation.positions),
                    "changes": [list(row) for row in preparation.changes],
                }, result["messages"])
                # Earlier readers can still open the base manifest for handoff traces.
                counts = validated["source_counts"]
                key = ("preparation_v3" if "compacted_active_history" in counts else
                       "preparation_v2" if "compacted_history" in counts else "preparation")
                result[key] = validated
        except (AttributeError, TypeError, ValueError):
            pass  # Older or incompatible provenance must not hide the attempt or its base manifest.
    for kind in _HANDOFF_SOURCES:
        if (handoff := getattr(manifest, kind, None)) is not None:
            try:
                result[kind] = _validate_handoff(
                    {name: getattr(handoff, name) for name in ("start", "end", "position", "identity")},
                    result["messages"], next((result[key] for key in _PREPARATION_KEYS if key in result), None),
                    kind=kind,
                )
            except (AttributeError, TypeError, ValueError):
                pass
    return result


def _validate_blocks(collection, kind):
    if not isinstance(collection, dict):
        raise ValueError("Invalid context block collection")
    total, blocks, omitted = (collection.get(key) for key in ("total", "blocks", "omitted"))
    cap = _CAP[kind]
    if total is not None and not _count(total):
        raise ValueError("Invalid context block total")
    if total is None or total <= cap:
        positions, expected_omission = range(1, (total or 0) + 1), []
    else:
        head, tail = cap // 2, total - cap // 2
        positions, expected_omission = (*range(1, head + 1), *range(tail + 1, total + 1)), [head + 1, tail]
    if (
        not isinstance(blocks, list) or len(blocks) != len(positions)
        or omitted != expected_omission
        or (expected_omission and not all(type(x) is int for x in omitted))
    ):
        raise ValueError("Invalid context block coverage")
    roles = {}
    for position, row in zip(positions, blocks, strict=True):
        if not isinstance(row, list) or len(row) != (5 if kind == "messages" else 4):
            raise ValueError("Invalid context block shape")
        recorded, label, identity, fingerprint, *pair = row
        if not _count(recorded) or recorded != position or any(
            value is not None and (not isinstance(value, str) or not _HASH.fullmatch(value))
            for value in (identity, fingerprint)
        ):
            raise ValueError("Invalid context block evidence")
        if kind == "messages":
            if not isinstance(label, str) or label not in _ROLES:
                raise ValueError("Invalid context message role")
            if pair[0] is not None and (
                label != "tool" or not _count(pair[0]) or roles.get(pair[0]) != "assistant"
            ):
                raise ValueError("Invalid context request pairing")
            roles[position] = label
        elif label is not None and (not isinstance(label, str) or label not in PUBLIC_TOOLS):
            raise ValueError("Invalid context tool label")
    return {"total": total, "blocks": blocks, "omitted": omitted}


def _validate_preparation(preparation, messages):
    if not isinstance(preparation, dict) or preparation.keys() != {"source_counts", "positions", "changes"}:
        raise ValueError("Invalid context preparation shape")
    counts, positions, changes = (preparation[key] for key in ("source_counts", "positions", "changes"))
    _validate_preparation_counts(counts, changes, messages["total"])
    if (not isinstance(positions, list) or len(positions) != len(messages["blocks"])
            or not all(isinstance(label, str) and label in counts for label in positions)
            or any(value > counts[label] for label, value in Counter(positions).items())):
        raise ValueError("Invalid context preparation coverage")
    return preparation


def _validate_preparation_counts(counts, changes, total):
    if (
        not isinstance(counts, dict) or counts.keys() - _SOURCE_LABELS.keys()
        or not all(_count(value) and value > 0 for value in counts.values())
        or not _count(total) or sum(counts.values()) != total
    ):
        raise ValueError("Invalid context preparation coverage")
    if not isinstance(changes, list) or len(changes) > len(_ACTION_LABELS) * len(_SOURCE_LABELS):
        raise ValueError("Invalid context preparation actions")
    seen = set()
    for row in changes:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Invalid context preparation action")
        action, label, count = row
        if (
            not isinstance(action, str) or action not in _ACTION_LABELS
            or not isinstance(label, str) or label not in _ACTION_SOURCES.get(action, _SOURCE_LABELS)
            or (action, label) in seen or not _count(count) or count == 0
        ):
            raise ValueError("Invalid context preparation action")
        seen.add((action, label))


def _valid_estimated_budget(budget):
    return (isinstance(budget, dict) and budget.keys() <= _BUDGET_LABELS.keys()
            and all(_count(value) for value in budget.values()))


def context_packing_fields(manifest, messages):
    """Project observed packing counts, without any block positions or identities."""
    if manifest is None:
        return {}
    try:
        evidence = manifest_fields(manifest)
    except (AttributeError, TypeError, ValueError):
        return {}
    packing = {}
    if budget := evidence["estimated_budget"]:
        packing["estimated_budget"] = budget
    if (truncated := evidence["truncation_observed"]) is not None:
        packing["truncation_observed"] = truncated
    if preparation := next((evidence[key] for key in _PREPARATION_KEYS if key in evidence), None):
        if _count(messages) and messages == evidence["messages"]["total"]:
            packing["preparation"] = {key: preparation[key] for key in ("source_counts", "changes")}
    return packing


def observed_packing_fields(observation, messages):
    """Validate the lightweight llmcore observation before it becomes journal metadata."""
    if observation is None:
        return {}
    try:
        raw_budget, sources, changes = observation.estimated_budget, observation.source_counts, observation.changes
        if not isinstance(raw_budget, tuple) or len(raw_budget) > len(_BUDGET_LABELS):
            return {}
        budget = dict(raw_budget)
        if len(budget) != len(raw_budget):
            return {}
        packing = {"estimated_budget": budget} if budget else {}
        if (truncated := observation.truncation_observed) is not None:
            packing["truncation_observed"] = truncated
        if sources is not None:
            if (not isinstance(sources, tuple) or len(sources) > len(_SOURCE_LABELS)
                    or not isinstance(changes, tuple) or len(changes) > len(_ACTION_LABELS) * len(_SOURCE_LABELS)
                    or not all(isinstance(change, tuple) and len(change) == 3 for change in changes)):
                return {}
            source_counts = dict(sources)
            if len(source_counts) != len(sources):
                return {}
            packing["preparation"] = {"source_counts": source_counts, "changes": [list(change) for change in changes]}
    except (AttributeError, TypeError, ValueError):
        return {}
    return packing if valid_context_packing(packing, messages) else {}


def valid_context_packing(packing, messages):
    if not (isinstance(packing, dict) and packing
            and packing.keys() <= {"estimated_budget", "truncation_observed", "preparation"}):
        return False
    if "estimated_budget" in packing and not _valid_estimated_budget(packing["estimated_budget"]):
        return False
    if "truncation_observed" in packing and type(packing["truncation_observed"]) is not bool:
        return False
    if "preparation" in packing:
        preparation = packing["preparation"]
        if not isinstance(preparation, dict) or preparation.keys() != {"source_counts", "changes"}:
            return False
        try:
            _validate_preparation_counts(preparation["source_counts"], preparation["changes"], messages)
        except ValueError:
            return False
    return True


def _validate_handoff(handoff, messages, preparation, *, kind):
    if not isinstance(handoff, dict) or handoff.keys() != {"start", "end", "position", "identity"}:
        raise ValueError("Invalid prepared history range")
    start, end, position, identity = (handoff[key] for key in ("start", "end", "position", "identity"))
    source = _HANDOFF_SOURCES[kind]
    if (
        not all(_count(value) for value in (start, end, position, messages["total"]))
        or end <= start or not 1 <= position <= messages["total"]
        or not isinstance(identity, str) or not _HASH.fullmatch(identity)
    ):
        raise ValueError("Invalid prepared history replacement")
    for index, block in enumerate(messages["blocks"]):
        if block[0] == position and (
            block[1:3] != ["assistant", identity]
            or (preparation and preparation["positions"][index] != source)
        ):
            raise ValueError("History replacement differs from its prepared message")
    if preparation and (
        preparation["source_counts"].get(source) != 1
        or sum(count for action, _, count in preparation["changes"] if action == kind) != end - start
    ):
        raise ValueError("History range differs from preparation evidence")
    return handoff


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("Invalid context manifest version")
    budget = manifest.get("estimated_budget")
    if not _valid_estimated_budget(budget):
        raise ValueError("Invalid context estimate")
    truncation = manifest.get("truncation_observed")
    if truncation is not None and type(truncation) is not bool:
        raise ValueError("Invalid context truncation evidence")
    result = {
        "version": 1,
        **{kind: _validate_blocks(manifest.get(kind), kind) for kind in _CAP},
        "estimated_budget": budget,
        "truncation_observed": truncation,
    }
    if sum(key in manifest for key in _PREPARATION_KEYS) > 1:
        raise ValueError("Multiple context preparation representations")
    for key in _PREPARATION_KEYS:
        if key in manifest:
            result["preparation"] = _validate_preparation(manifest[key], result["messages"])
    for kind in _HANDOFF_SOURCES:
        if kind in manifest:
            result[kind] = _validate_handoff(
                manifest[kind], result["messages"], result.get("preparation"), kind=kind,
            )
    prior, active = (result.get(kind) for kind in _HANDOFF_SOURCES)
    if prior and active and (prior["end"] >= active["start"] or prior["position"] >= active["position"]
                             or prior["identity"] == active["identity"]):
        raise ValueError("Invalid active-turn replacement order")
    return result


def _coverage(collection):
    return {
        "total": collection["total"], "omitted": collection["omitted"],
        "observed": len(collection["blocks"]),
        "fingerprinted": sum(row[3] is not None for row in collection["blocks"]),
    }


def _preparation_summary(manifest):
    if preparation := manifest.get("preparation"):
        return {key: preparation[key] for key in ("source_counts", "changes")}
    return None


def context_summary(manifest):
    return {
        **{kind: _coverage(manifest[kind]) for kind in _CAP},
        "native_pairs_observed": sum(row[4] is not None for row in manifest["messages"]["blocks"]),
        "estimated_budget": manifest["estimated_budget"],
        "truncation_observed": manifest["truncation_observed"],
        **({"preparation": preparation} if (preparation := _preparation_summary(manifest)) is not None else {}),
        **{kind: {key: handoff[key] for key in ("start", "end", "position")}
           for kind in _HANDOFF_SOURCES if (handoff := manifest.get(kind)) is not None},
    }


def _match(left, right, *, messages):
    available_left, available_right = set(range(len(left))), set(range(len(right)))
    pairs = []
    # Prefer a specific occurrence when the same identity was reused. Fall back
    # to content when preparation regenerated message IDs.
    for fields in ((2, 3), (2,), (3,)):
        def key(row):
            values = tuple(row[field] for field in fields)
            return (row[1] if messages else None, *values) if all(value is not None for value in values) else None

        buckets = defaultdict(deque)
        for index in sorted(available_right):
            if signature := key(right[index]):
                buckets[signature].append(index)
        for index in sorted(available_left):
            if signature := key(left[index]):
                if candidates := buckets.get(signature):
                    dest = candidates.popleft()
                    pairs.append((left[index], right[dest]))
                    available_left.remove(index)
                    available_right.remove(dest)
    return pairs, [left[i] for i in sorted(available_left)], [right[i] for i in sorted(available_right)]


def _one_side(row, *, before, other, messages):
    complete = (
        other["total"] is not None and not other["omitted"]
        and all(block[3] is not None for block in other["blocks"] if not messages or block[1] == row[1])
        and row[3] is not None
    )
    disposition = ("removed" if before else "added") if complete else (
        "only_observed_before" if before else "only_observed_after"
    )
    return {
        "before": row[0] if before else None, "after": None if before else row[0],
        "label": row[1], "changes": [disposition],
        **({"paired_before" if before else "paired_after": row[4]} if messages else {}),
    }


def _compare_blocks(before, after, *, messages, before_sources=None, after_sources=None):
    pairs, missing, added = _match(before["blocks"], after["blocks"], messages=messages)
    after_rank = {new[0]: i for i, (_, new) in enumerate(sorted(pairs, key=lambda pair: pair[1][0]))}
    position_map = {old[0]: new[0] for old, new in pairs}
    changes = []
    unchanged = 0
    for rank, (old, new) in enumerate(sorted(pairs, key=lambda pair: pair[0][0])):
        kinds = []
        old_source = before_sources.get(old[0]) if before_sources else None
        new_source = after_sources.get(new[0]) if after_sources else None
        if old_source and new_source and old_source != new_source:
            kinds.append("source_changed")
        if old[3] is None or new[3] is None:
            kinds.append("equality_unavailable")
        elif old[3] != new[3]:
            kinds.append("content_changed" if messages else "schema_changed")
        if rank != after_rank[new[0]]:
            kinds.append("reordered")
        if messages and (old[4] is not None or new[4] is not None):
            if old[4] is None or new[4] is None or old[4] not in position_map:
                kinds.append("pairing_unavailable")
            elif position_map[old[4]] != new[4]:
                kinds.append("pairing_changed")
        if kinds:
            changes.append({
                "before": old[0], "after": new[0], "label": new[1] or old[1], "changes": kinds,
                **({"paired_before": old[4], "paired_after": new[4]} if messages else {}),
            })
        else:
            unchanged += 1
    changes.extend(_one_side(row, before=True, other=after, messages=messages) for row in missing)
    changes.extend(_one_side(row, before=False, other=before, messages=messages) for row in added)
    for row in changes:
        if before_sources is not None and row["before"] in before_sources:
            row["source_before"] = before_sources[row["before"]]
        if after_sources is not None and row["after"] in after_sources:
            row["source_after"] = after_sources[row["after"]]
    changes.sort(key=lambda row: (row["before"] is None, row["before"] or row["after"]))
    return {
        "before": _coverage(before), "after": _coverage(after),
        "unchanged_matches": unchanged, "changes": changes,
    }


def compare_draft_preparations(preparations):
    """Compare locally prepared inputs with one transient key and no saved trace."""
    from secrets import token_bytes

    from llmcore.routing.context_manifest import AttemptContextPolicy, capture_context

    policy = AttemptContextPolicy(token_bytes(32))
    observations = []
    for details in preparations:
        messages = details["prepared_messages"]
        manifest = manifest_fields(capture_context(policy, messages, None, None))["messages"]
        sources = (details.get("preparation_evidence") or {}).get("sources") or ()
        origins = {row[0]: sources[row[0] - 1] for row in manifest["blocks"]} if len(sources) == len(messages) else None
        observations.append((manifest, origins))
    before, before_sources = observations[0]
    return [_compare_blocks(before, after, messages=True, before_sources=before_sources, after_sources=after_sources)
            for after, after_sources in observations[1:]]


def _select_attempt(attempts, selector):
    if selector.isascii() and selector.isdecimal() and len(selector) <= 10:
        index = int(selector)
        if 1 <= index <= len(attempts):
            return index, attempts[index - 1]
    if _HASH.fullmatch(selector):
        for index, attempt in enumerate(attempts, 1):
            if attempt["provider_attempt"] == selector:
                return index, attempt
    raise ValueError("Use an attempt number or ID from this trace")


def _origins(manifest):
    if preparation := manifest.get("preparation"):
        return {row[0]: origin for row, origin in zip(
            manifest["messages"]["blocks"], preparation["positions"], strict=True,
        )}
    return None


def _observed_labels(collection, *, messages):
    labels = Counter(row[1] for row in collection["blocks"] if row[1] is not None)
    return {
        **_coverage(collection),
        "labels": dict(sorted(labels.items())),
        **({"native_pairs_observed": sum(row[4] is not None for row in collection["blocks"])} if messages
           else {"unlabelled": len(collection["blocks"]) - sum(labels.values())}),
    }


def compare_contexts(report, left, right, *, against=None):
    other = report if against is None else against
    a_number, a = _select_attempt(report.get("provider_attempts", ()), left)
    b_number, b = _select_attempt(other.get("provider_attempts", ()), right)
    before, after = a.get("context_manifest"), b.get("context_manifest")
    if not report.get("context_comparison") or not other.get("context_comparison") or before is None or after is None:
        raise ValueError("Both attempts need context manifests. Record with --trace-context.")
    result = {
        "boundary": "normalized_adapter_input",
        "before": {"number": a_number, **{k: a[k] for k in ("provider_attempt", "configured_instance", "model")}},
        "after": {"number": b_number, **{k: b[k] for k in ("provider_attempt", "configured_instance", "model")}},
        "estimated_budget_changes": {
            key: {"before": old, "after": new, "delta": new - old if old is not None and new is not None else None}
            for key in _BUDGET_LABELS
            if (old := before["estimated_budget"].get(key)) != (new := after["estimated_budget"].get(key))
        },
        "truncation_observed": {
            "before": before["truncation_observed"], "after": after["truncation_observed"],
        },
        **(
            {"preparation": {"before": _preparation_summary(before), "after": _preparation_summary(after)}}
            if "preparation" in before or "preparation" in after else {}
        ),
    }
    if against is None:
        result["messages"] = _compare_blocks(
            before["messages"], after["messages"], messages=True,
            before_sources=_origins(before), after_sources=_origins(after),
        )
        result["tools"] = _compare_blocks(before["tools"], after["tools"], messages=False)
    else:
        # Fingerprints and identities are keyed per capture. Even matching
        # bytes here would not establish equality of the observed contents.
        result["comparison"] = "cross_capture_structure"
        for side, capture in (("before", report), ("after", other)):
            result[side].update(capture_run=capture.get("run"), capture_closed=capture.get("closed"))
        for kind in _CAP:
            result[kind] = {
                side: _observed_labels(manifest[kind], messages=kind == "messages")
                for side, manifest in (("before", before), ("after", after))
            }
    return result


def _context_delta(earlier, later):
    old_budget, new_budget = (manifest["estimated_budget"] for manifest in (earlier, later))
    counts = {}
    for kind in _CAP:
        comparison = _compare_blocks(
            earlier[kind], later[kind], messages=kind == "messages",
            before_sources=_origins(earlier) if kind == "messages" else None,
            after_sources=_origins(later) if kind == "messages" else None,
        )
        counts[kind] = dict(Counter(change for row in comparison["changes"] for change in row["changes"]))
    source_delta = None
    if "preparation" in earlier and "preparation" in later:
        old, new = (manifest["preparation"]["source_counts"] for manifest in (earlier, later))
        source_delta = preparation_source_delta(old, new)
    return {
        "estimate_delta": {key: new_budget[key] - old_budget[key] for key in _BUDGET_LABELS
                           if key in old_budget and key in new_budget},
        "block_changes": counts,
        **({"source_count_delta": source_delta} if source_delta is not None else {}),
    }


def _context_transition(before, after):
    return {"from_attempt": before["number"], **_context_delta(before["context_manifest"], after["context_manifest"])}


def draft_difference(before, after):
    counts = {}
    for kind in _CAP:
        earlier, later = (_coverage(manifest[kind]) for manifest in (before, after))
        counts[kind] = {"draft": earlier["total"], "observed": later["total"],
                        "draft_fingerprinted": earlier["fingerprinted"], "observed_fingerprinted": later["fingerprinted"]}
    return {"status": "compared", "counts": counts, **_context_delta(before, after)}


_DRAFT_CHANGE_LABELS = frozenset({
    "added", "removed", "only_observed_before", "only_observed_after",
    "source_changed", "equality_unavailable", "content_changed", "schema_changed", "reordered",
    "pairing_unavailable", "pairing_changed",
})


def validate_draft_difference(row):
    if not isinstance(row, dict):
        raise ValueError("Invalid draft context comparison")
    status = row.get("status")
    if status in ("route_not_previewed", "adapter_input_unavailable", "draft_preparation_unavailable") and row.keys() == {"status"}:
        return row
    required = {"status", "counts", "estimate_delta", "block_changes"}
    if status != "compared" or not required <= row.keys() <= required | {"source_count_delta"}:
        raise ValueError("Invalid draft context comparison")
    counts, blocks = row["counts"], row["block_changes"]
    if not all(isinstance(value, dict) and value.keys() == _CAP.keys() for value in (counts, blocks)):
        raise ValueError("Invalid draft context coverage")
    for kind, cap in _CAP.items():
        item = counts[kind]
        if not isinstance(item, dict) or item.keys() != {"draft", "observed", "draft_fingerprinted", "observed_fingerprinted"}:
            raise ValueError("Invalid draft context counts")
        for side in ("draft", "observed"):
            total, observed = item[side], item[f"{side}_fingerprinted"]
            if ((total is not None and not _count(total)) or not _count(observed)
                    or observed > min(cap, total or 0)):
                raise ValueError("Invalid draft context coverage")
        changes = blocks[kind]
        if (not isinstance(changes, dict) or not changes.keys() <= _DRAFT_CHANGE_LABELS
                or any(not _count(value) or not 1 <= value <= 2 * cap for value in changes.values())):
            raise ValueError("Invalid draft context change counts")
    for field, labels in (("estimate_delta", _BUDGET_LABELS), ("source_count_delta", _SOURCE_LABELS)):
        if field in row:
            values = row[field]
            if (not isinstance(values, dict) or not values.keys() <= labels.keys()
                    or any(type(value) is not int or abs(value) > 2**63 - 1 for value in values.values())):
                raise ValueError("Invalid draft context delta")
    return row


def context_progression(report, *, last=None):
    """Compare observed normalized inputs and pair each with its transport evidence."""
    rows, prior = [], {}
    capture = report.get("provider_capture", {})
    pressure = {entry["attempt"]: entry["journal_seq"] for entry in report.get("pressure_bindings", ())}
    attempts = report.get("provider_attempts", ())
    omitted = max(0, len(attempts) - last) if last is not None else 0
    for number, attempt in enumerate(attempts, 1):
        lane = tuple(attempt.get(key) for key in ("participant", "seat", "brief_revision", "darwin_phase"))
        previous = prior.get(lane)
        manifest = "context_manifest" in attempt and "required_input_tokens" not in attempt
        # A confirmed preflight refusal never supplied adapter input. An
        # unobserved input otherwise breaks the comparison chain.
        if "required_input_tokens" not in attempt:
            prior[lane] = {**attempt, "number": number} if manifest else None
        if number <= omitted:
            continue
        item = {"number": number, **{key: attempt[key] for key in (
            "attempt", "provider_attempt", "provider", "configured_instance", "model", "reported_model",
            "route_ordinal", "participant", "round", "seat", "darwin_phase", "outcome",
            "required_input_tokens", "available_input_tokens", "required_context_source",
            "native_input", "native_inputs",
        ) if key in attempt}}
        item["adapter_entry_observed"] = "adapter_entered" in attempt["phases"]
        item["usage"] = {key: attempt[key] for key in _USAGE_FIELDS if key in attempt}
        if adoption := attempt.get("reply_adoption"):
            item.update(outcome="settled", provider_outcome=attempt["outcome"], usage=adoption["usage"],
                        reply_adoption=adoption)
        if "draft_context" in attempt:
            item["draft_context"] = attempt["draft_context"]
        if (sequence := pressure.get(attempt.get("attempt"))) is not None:
            item["pressure_sequence"] = sequence
        evidence = attempt.get("context")
        if evidence is not None:
            item["input"] = evidence
            budget = evidence["estimated_budget"]
            if {"available_context_tokens", "final_token_count"} <= budget.keys():
                item["estimated_headroom"] = budget["available_context_tokens"] - budget["final_token_count"]
        if (http := attempt.get("http")) is not None:
            item["http"] = {
                **{key: http[key] for key in ("status", "missing_observations", "exchange_limit")},
                "requests": [
                    {"exchange": row["exchange"], **{key: row["request"][key] for key in (
                        "state", "endpoint", "byte_count", "wire_tool_catalog",
                    ) if key in row["request"]},
                     **({"response_status": row["response"]["status_code"]} if "status_code" in row["response"] else {}),
                     **({"native_input": row["native_input"]} if "native_input" in row else {})}
                    for row in http["exchanges"]
                ],
            }
        if manifest and previous is not None:
            item["transition"] = _context_transition(previous, attempt)
        rows.append(item)
    return {
        "schema": "wairu.trace.context.v1", "run": report["run"], "capture_closed": report["closed"],
        **({"turn_id": report["turn_id"]} if "turn_id" in report else {}),
        "context_capture_enabled": report.get("context_comparison", False),
        **({"draft_context_tracked": True} if report.get("draft_context_tracked") else {}),
        "missing_capture_events": report["missing_events"],
        "missing_provider_observations": capture.get("missing_observations", 0),
        "unavailable_provider_calls": capture.get("unavailable_calls", []),
        **({"earlier_reply_adoptions": report["earlier_reply_adoptions"]} if "earlier_reply_adoptions" in report else {}),
        **({"omitted_prefix": omitted} if omitted else {}),
        "attempts": rows,
    }


def format_context_progression(report, *, capture_state=None):
    from wairu.sessions.recorded_provider import format_native_input
    from wairu.sessions.trace_adoption import format_reply_adoption

    state = capture_state or ("closed" if report["capture_closed"] else "open or interrupted")
    lines = [f"Context progression · capture {state}"]
    if not report["context_capture_enabled"]:
        lines.append("Use /trace capture context or --trace-context for preparation and message changes.")
    if omitted := report.get("omitted_prefix"):
        lines.append(f"Showing the latest {len(report['attempts'])} attempts · {omitted:,} earlier attempts")
    if report["missing_capture_events"] or report["missing_provider_observations"]:
        lines.append(f"Missing observations · {report['missing_capture_events']} capture · "
                     f"{report['missing_provider_observations']} provider")
    if report["unavailable_provider_calls"]:
        lines.append(f"Calls without provider observations · {len(report['unavailable_provider_calls'])}")
    if report.get("draft_context_tracked") and not any("draft_context" in row for row in report["attempts"]):
        lines.append("Tracked draft · no recorded adapter comparison in this view")
    lines.extend(format_reply_adoption(reply) for reply in report.get("earlier_reply_adoptions", ()))
    for row in report["attempts"]:
        provider = row.get("configured_instance") or row.get("provider") or "unknown provider"
        lines.append(f"Attempt {row['number']} · host call {row['attempt']} · {provider} · "
                     f"{row.get('model') or 'unknown model'} · {row['outcome']}")
        if adoption := row.get("reply_adoption"):
            lines.append(f"  {format_reply_adoption(adoption)} · provider observation {row['provider_outcome']}")
        if sequence := row.get("pressure_sequence"):
            lines.append(f"  Launch pressure decision · turn sequence {sequence}")
        requests = row.get("http", {}).get("requests", ())
        paired = {request["exchange"] for request in requests if "native_input" in request}
        estimates = row.get("native_inputs") or ([row["native_input"]] if "native_input" in row else [])
        lines.extend(f"  Prepared wire input · {format_native_input(estimate)}"
                     for estimate in estimates if estimate["exchange"] not in paired)
        if (required := row.get("required_input_tokens")) is not None:
            lines.append(f"  Preflight refused · {required:,} required · {row['available_input_tokens']:,} available")
        elif evidence := row.get("input"):
            budget = evidence["estimated_budget"]
            if "final_token_count" in budget:
                lines.append(f"  Prepared messages · {budget['final_token_count']:,} estimated tokens")
            if "estimated_headroom" in row:
                lines.append(f"  Estimated input headroom · {row['estimated_headroom']:,} tokens")
            if preparation := evidence.get("preparation"):
                sources = preparation["source_counts"]
                if sources:
                    lines.append("  Message sources · " + " · ".join(
                        f"{_SOURCE_LABELS[key]} {count:,}" for key, count in sources.items()
                    ))
                lines.extend(f"  {line}" for line in format_preparation_changes(preparation))
            if handoff := evidence.get("history_handoff"):
                lines.append(f"  Observed history handoff · {handoff['end'] - handoff['start']:,} saved messages replaced")
            if handoff := evidence.get("active_history_handoff"):
                lines.append(f"  Observed active-turn handoff · {handoff['end'] - handoff['start']:,} saved messages replaced")
        else:
            lines.append("  Preparation evidence unavailable")
        if transition := row.get("transition"):
            if (delta := transition["estimate_delta"].get("final_token_count")) is not None:
                lines.append(f"  Prepared token change from attempt {transition['from_attempt']} · {delta:+,}")
            for kind, changes in transition["block_changes"].items():
                if changes:
                    lines.append(f"  {kind.capitalize()} · " + " · ".join(
                        f"{count:,} {change.replace('_', ' ')}" for change, count in changes.items()
                    ))
        if draft := row.get("draft_context"):
            lines.extend(_format_draft_difference(draft))
        if (usage := row["usage"]) and not adoption:
            parts = (f"{usage[key]:,} {label}" for key, label in zip(
                _USAGE_FIELDS, ("prompt", "completion", "cached prompt"), strict=True,
            ) if key in usage)
            lines.append("  Reported tokens · " + " · ".join(parts))
        for request in requests:
            size = f"{request['byte_count']:,} bytes" if "byte_count" in request else "size unavailable"
            status = f" · HTTP {request['response_status']}" if "response_status" in request else ""
            lines.append(f"  HTTP request {request['exchange']} · {size}{status}")
            if native := format_native_input(request.get("native_input")):
                lines.append(f"    Prepared wire input · {native}")
    return "\n".join(lines)


def _format_draft_difference(draft):
    status = draft["status"]
    if status == "draft_preparation_unavailable":
        return ["  Tracked draft · local preparation unavailable"]
    if status == "route_not_previewed":
        return ["  Tracked draft · this route was outside the preview"]
    if status != "compared":
        return ["  Tracked draft · prepared adapter input unavailable"]
    lines = ["  Tracked draft → adapter input"]
    for kind, item in draft["counts"].items():
        old, new = (item[side] if item[side] is not None else "unknown" for side in ("draft", "observed"))
        covered = f"{item['draft_fingerprinted']} → {item['observed_fingerprinted']} compared by fingerprint"
        lines.append(f"    {kind.capitalize()} · {old} → {new} · {covered}")
        if changes := draft["block_changes"][kind]:
            counts = " · ".join(f"{count} {change.replace('_', ' ')}" for change, count in changes.items())
            lines.append(f"    {counts}")
    if delta := draft["estimate_delta"].get("final_token_count"):
        lines.append(f"    Estimated prepared message change · {delta:+,} tokens")
    if sources := draft.get("source_count_delta"):
        counts = " · ".join(f"{_SOURCE_LABELS[key]} {value:+,}" for key, value in sources.items())
        lines.append(f"    Message sources · {counts}")
    return lines


def format_preparation_changes(preparation):
    return [
        f"{_ACTION_LABELS[action]} · {count} message{'s' if count != 1 else ''} · {_SOURCE_LABELS[source]}"
        for action, source, count in preparation["changes"]
    ]


def preparation_source_delta(before, after):
    return {key: after.get(key, 0) - before.get(key, 0) for key in _SOURCE_LABELS
            if after.get(key, 0) != before.get(key, 0)}


def preparation_truncated_input(observed, changes=()):
    """Interpret older llmcore observations using their typed preparation evidence."""
    if observed is True and changes and all(action in _HANDOFF_SOURCES for action, _, _ in changes):
        return False
    return observed


def context_packing_rows(packing):
    rows = []
    if budget := packing.get("estimated_budget"):
        values = [f"{label} {budget[key]:,}" for key, label in _BUDGET_LABELS.items() if key in budget]
        if {"available_context_tokens", "final_token_count"} <= budget.keys():
            headroom = budget["available_context_tokens"] - budget["final_token_count"]
            values.append(f"headroom {headroom:,}")
        rows.append(("Estimated context tokens", " · ".join(values)))
    preparation = packing.get("preparation") or {}
    truncated = preparation_truncated_input(packing.get("truncation_observed"), preparation.get("changes"))
    if truncated is not None:
        rows.append(("Preparation truncated input", "Yes" if truncated else "No"))
    if preparation:
        if sources := preparation["source_counts"]:
            rows.append(("Prepared message sources", " · ".join(
                f"{_SOURCE_LABELS[key]} {count:,}" for key, count in sources.items()
            )))
        rows.extend(("Context packing", change) for change in format_preparation_changes(preparation))
    return rows


def format_context_diff(report):
    a, b = report["before"], report["after"]
    lines = [f"Prepared context · attempt {a['number']} → {b['number']}"]
    structural = report.get("comparison") == "cross_capture_structure"
    if structural:
        lines.append("Across captures · content and schema equality unavailable")
        for side, attempt in (("Before", a), ("After", b)):
            route = " / ".join(value for key in ("configured_instance", "model") if (value := attempt[key]))
            partial = " · capture has no closing record" if attempt["capture_closed"] is False else ""
            lines.append(f"  {side} · {route or 'route unavailable'}{partial}")
    for kind in ("messages", "tools"):
        entry = report[kind]
        before, after = entry["before"], entry["after"]
        old_total = before["total"] if before["total"] is not None else "unknown"
        new_total = after["total"] if after["total"] is not None else "unknown"
        counts = f"{before['observed']} → {after['observed']} observed" if structural else (
            f"{entry['unchanged_matches']} unchanged matches"
        )
        lines.append(f"{kind.capitalize()} · {old_total} → {new_total} · {counts}")
        for boundary, coverage in (("before", before), ("after", after)):
            if gap := coverage["omitted"]:
                lines.append(f"  {boundary} positions {gap[0]}–{gap[1]} omitted")
        if structural:
            for label in sorted(before["labels"].keys() | after["labels"].keys()):
                lines.append(f"  {label} · {before['labels'].get(label, 0)} → {after['labels'].get(label, 0)} observed")
            field, label = ("native_pairs_observed", "Native request/result links") if kind == "messages" else (
                "unlabelled", "Unlabelled tools"
            )
            lines.append(f"  {label} · {before[field]} → {after[field]} observed")
        for row in entry.get("changes", ()):
            old, new = row["before"] or "—", row["after"] or "—"
            label = row["label"] or kind.removesuffix("s")
            changes = ", ".join(item.replace("_", " ") for item in row["changes"])
            pair = ""
            if row.get("paired_before") is not None or row.get("paired_after") is not None:
                pair = f" · request {row.get('paired_before') or '—'} → {row.get('paired_after') or '—'}"
            origin = ""
            if "source_before" in row or "source_after" in row:
                first = _SOURCE_LABELS.get(row.get("source_before"), "—")
                second = _SOURCE_LABELS.get(row.get("source_after"), "—")
                origin = f" · {first}" if first == second else f" · {first} → {second}"
            lines.append(f"  {label} {old} → {new} · {changes}{pair}{origin}")
    if preparation := report.get("preparation"):
        lines.append("Preparation by source")
        left, right = (preparation[side] for side in ("before", "after"))
        left_counts, right_counts = (entry["source_counts"] if entry is not None else {} for entry in (left, right))
        for label in _SOURCE_LABELS:
            if label in left_counts or label in right_counts:
                old = left_counts.get(label, 0) if left is not None else "unknown"
                new = right_counts.get(label, 0) if right is not None else "unknown"
                lines.append(f"  {_SOURCE_LABELS[label]} · {old} → {new} messages")
        for side, entry in (("Before", left), ("After", right)):
            if entry is None:
                lines.append(f"  {side} · source evidence unavailable")
            elif changes := format_preparation_changes(entry):
                lines.extend(f"  {side} · {change}" for change in changes)
    if budget := report["estimated_budget_changes"]:
        lines.append("Estimated context budget")
        for field, change in budget.items():
            old = change["before"] if change["before"] is not None else "unknown"
            new = change["after"] if change["after"] is not None else "unknown"
            lines.append(f"  {_BUDGET_LABELS[field]} · {old} → {new} tokens")
    return "\n".join(lines)
