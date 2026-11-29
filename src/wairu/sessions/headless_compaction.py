"""Compact settled history before a subsequent native tool request."""

import asyncio
import json
import re
from itertools import product

from wairu.sessions.saved_text_reads import (
    MAX_SAVED_TEXT_READS, SAVED_TEXT_READ_POLICY, SAVED_TEXT_READ_TOOL, match_saved_text_reads, saved_text_reads_enabled,
)

HEADLESS_COMPACTION_EVENT = "context.headless_compacted"
HEADLESS_COMPACTION_SKIPPED = "context.headless_compaction_skipped"
WORKER_COMPACTION_EVENT = "context.worker_compacted"
ROLLING_COMPACTION_EVENTS = (HEADLESS_COMPACTION_EVENT, WORKER_COMPACTION_EVENT)
_DIGEST = re.compile(r"[0-9a-f]{64}")
ROLLING_READ_EVIDENCE = 1
WORKTREE_ROLLING_READ_EVIDENCE = 2
_WATERMARK_UNITS = ("tokens", "bytes")
_REPLAY_FIELDS = {"role", "content", "tool_calls", "tool_call_id", "reasoning_content", "reasoning_details"}
_SKIP_OUTCOMES = {"no_eligible_cut", "compaction_unavailable", "no_reduction"}


def headless_compaction_policy(settings):
    if not isinstance(settings, dict):
        return None
    thresholds = {
        f"threshold_{unit}": settings[key]
        for unit in _WATERMARK_UNITS if (key := f"headless_threshold_{unit}") in settings
    }
    reopen = settings.get("headless_reopen_text_reads", False)
    if type(reopen) is not bool or (reopen and not thresholds):
        raise ValueError("headless_reopen_text_reads requires a boolean and an enabled headless watermark")
    if not thresholds:
        return None
    from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT

    policy = {**thresholds, "keep_recent": settings.get("keep_recent", DEFAULT_KEEP_RECENT),
              "rolling_read_evidence": SAVED_TEXT_READ_POLICY if reopen else ROLLING_READ_EVIDENCE}
    if not valid_headless_compaction_policy(policy):
        raise ValueError("Headless compaction watermarks and keep_recent must be positive integers")
    return policy


def valid_headless_compaction_policy(policy):
    if not isinstance(policy, dict):
        return False
    base = dict(policy)
    version = base.pop("rolling_read_evidence", ROLLING_READ_EVIDENCE)
    thresholds = base.keys() - {"keep_recent"}
    return (type(version) is int and version in (ROLLING_READ_EVIDENCE, SAVED_TEXT_READ_POLICY)
            and "keep_recent" in base and bool(thresholds) and thresholds <= {"threshold_tokens", "threshold_bytes"}
            and all(type(value) is int and 0 < value < 2**53 for value in base.values()))


def worker_rolling_policy(opened):
    policy = opened.get("compaction") or {}
    if "rolling_threshold_tokens" in policy:
        return {
            "threshold_tokens": policy["rolling_threshold_tokens"], "keep_recent": policy["keep_recent"],
            **({"rolling_read_evidence": policy["rolling_read_evidence"]} if "rolling_read_evidence" in policy else {}),
            **({"preserve_worktree_reads": True} if (
                policy.get("rolling_read_evidence") == WORKTREE_ROLLING_READ_EVIDENCE and opened.get("worker", {}).get("worktree")
            ) else {}),
        }
    return None


def _rolling_watermarks(policy):
    return {unit: policy[key] for unit in _WATERMARK_UNITS if (key := f"threshold_{unit}") in policy}


def _reduces_pressure(before, after, watermarks):
    exceeded = False
    for unit, watermark in watermarks.items():
        if before[unit] >= watermark:
            exceeded = True
            if after[unit] >= before[unit]:
                return False
        elif after[unit] >= watermark:
            return False
    return exceeded


def valid_rolling_skip(body, policy):
    watermarks = _rolling_watermarks(policy)
    if ("bytes" not in watermarks or body.keys() != {
        "step", "outcome", "before_tokens", "before_bytes", *(f"watermark_{unit}" for unit in watermarks),
    } or not isinstance(body["outcome"], str) or body["outcome"] not in _SKIP_OUTCOMES):
        return False
    return (
        all(type(body[f"before_{unit}"]) is int and 0 < body[f"before_{unit}"] < 2**53 for unit in _WATERMARK_UNITS)
        and all(type(body[f"watermark_{unit}"]) is int and body[f"watermark_{unit}"] == bound
                for unit, bound in watermarks.items())
        and any(body[f"before_{unit}"] >= bound for unit, bound in watermarks.items())
    )


def valid_rolling_cut(body, policy, previous, *, worker=False):
    watermarks = _rolling_watermarks(policy)
    units = ("tokens", "bytes") if "bytes" in watermarks else ("tokens",)
    fields = {"step", "store", "source_ids", "source_digest", "text", "outcome"}
    fields.update(f"{prefix}_{unit}" for unit in units for prefix in ("before", "after"))
    fields.update(f"watermark_{unit}" for unit in watermarks)
    if worker:
        fields.add("retain_assignment")
        if (type(body.get("retain_assignment")) is not bool
                or ((previous or {}).get("retain_assignment") and not body["retain_assignment"])):
            return False
    if policy.get("preserve_worktree_reads"):
        fields.add("exact_read_pages")
        if type(count := body.get("exact_read_pages")) is not int or not 0 <= count < 2**53:
            return False
    if not worker and saved_text_reads_enabled(policy):
        fields.add("saved_text_reads")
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
        and _reduces_pressure(before, after, watermarks)
        and isinstance(ids, list) and len(old) < len(ids)
        and body.get("exact_read_pages", 0) <= len(ids)
        and all(isinstance(ident, str) and ident for ident in ids) and len(set(ids)) == len(ids)
        and ids[:len(old)] == old
        and isinstance(digest, str) and digest.startswith("sha256:") and _DIGEST.fullmatch(digest[7:]) is not None
        and isinstance(store, str) and _DIGEST.fullmatch(store) is not None and (not previous or store == previous["store"])
        and isinstance(text, str) and 0 < len(text.encode()) <= 65_536 and bool(text.strip())
    )


async def rolling_compaction_options(client, receipts, step, request, options, policy, *, worker=False):
    """Bind a compacted prefix to this and later requests without rewriting saved history."""
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_archive import storage_binding
    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.coding_receipts import UnsettledTurn, history_receipt

    if not step:
        return options
    current = receipts.rolling_cut
    store = storage_binding(client)
    if current and current["store"] != store:
        raise UnsettledTurn("handoff_changed", "The rolling compaction session store changed")
    if (
        options.get("required_tool_result_ids") and not receipts.context_retry
        and (receipts.provider_attempt or {}).get("step", -1) < step
        and (current is None or current["step"] < step)
    ):
        try:
            session = await client.get_session(receipts.opened["llmcore_session_id"])
        except LLMCoreError as exc:
            raise UnsettledTurn("history_unavailable", "Could not read settled history for rolling compaction") from exc
        if history_receipt(session.messages)["digest"] != receipts.steps[step - 1]["history"]:
            raise UnsettledTurn("history_changed", "The settled history changed before rolling compaction")
        checkout = receipts.worker.checkout if policy.get("preserve_worktree_reads") else None
        diagnostic = not worker and "threshold_bytes" in policy and (receipts.rolling_skip or {}).get("step") != step
        decision = await _prepare_cut(
            session, policy, current, receipts.opened["prompt"], request, options,
            worker=worker, checkout=checkout, diagnose_skip=diagnostic, receipts=receipts,
        )
        if decision and decision["outcome"] == "compacted":
            kind = WORKER_COMPACTION_EVENT if worker else HEADLESS_COMPACTION_EVENT
            await receipts.add(kind, str(step), step=step, store=store, **decision)
            current = receipts.rolling_cut
        elif decision:
            await receipts.add(HEADLESS_COMPACTION_SKIPPED, str(step), step=step, **decision)
    if current is None:
        return options
    prepared = {**options, "history_handoff": _handoff(current)}
    if current.get("retain_assignment"):
        from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

        guidance = _assignment_guidance(options.get("request_guidance"), receipts.opened["prompt"])
        if len(guidance.encode()) > MAX_GUIDANCE_BYTES:
            raise UnsettledTurn("context_instructions_overflow", "The pinned worker assignment and guidance exceed the native limit")
        prepared["request_guidance"] = guidance
    return prepared


def _assignment_guidance(guidance, task):
    assignment = f"Original worker assignment:\n{task}"
    return f"{guidance}\n\n{assignment}" if guidance else assignment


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


async def _prepare_cut(session, policy, current, task, request, options, *, worker=False, checkout=None, diagnose_skip=False,
                       receipts=None):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, history_handoff_digest, resolve_history_handoff
    from llmcore.exceptions import ContextError
    from llmcore.models import Message, Role
    from llmcore.tokens import LocalMessageCounter

    from wairu.sessions.coding_handoff import _handoff, _literal_extract, _select_sources
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

    messages = session.messages
    task_positions = (index for index, msg in enumerate(messages)
                      if msg.role == Role.USER and (msg.content == task or (
                          worker and isinstance(msg.content, str) and msg.content.startswith(task + "\n\n")
                      )))
    task_index = max(task_positions, default=len(messages)) if worker else next(task_positions, len(messages))
    base = options.get("history_handoff") if worker else None
    try:
        base_range = resolve_history_handoff(session, base) if base else None
        active = resolve_history_handoff(session, _handoff(current)) if current else base_range
    except ContextError as exc:
        raise UnsettledTurn("handoff_changed", "The recorded history projection no longer matches the session") from exc
    # Keep the task at its original position unless extending an earlier handoff.
    start = base_range.start if base_range else task_index + 1
    covered, _, _ = _select_sources(messages[start:-1], policy["keep_recent"] - 1)
    ids = [message.id for message in covered]
    old = current["source_ids"] if current else list(base.source_message_ids) if base else []
    eligible = len(ids) > len(old) and ids[:len(old)] == old and task_index != len(messages)
    if not eligible and not diagnose_skip:
        return None
    projected = [*messages[:active.start], active.message, *messages[active.end:]] if active else messages
    # The assistant declaration in extras repeats the last saved assistant message.
    feedback = options["extra_messages"][1:]
    guidance = options.get("request_guidance")
    retain_assignment = bool(worker and start <= task_index < start + len(covered))
    before_guidance = _assignment_guidance(guidance, task) if (current or {}).get("retain_assignment") else guidance
    after_guidance = _assignment_guidance(guidance, task) if retain_assignment else guidance
    if retain_assignment and len(after_guidance.encode()) > MAX_GUIDANCE_BYTES:
        return None
    counter = LocalMessageCounter()
    watermarks = _rolling_watermarks(policy)

    async def measures(history, request_guidance):
        query = f"{request_guidance}\n\n{request}" if request_guidance else request
        inputs = [*history, *feedback, Message(role=Role.USER, content=query)]
        totals = {"tokens": await counter.count_message_tokens(inputs)}
        if "bytes" in watermarks:
            totals["bytes"] = await asyncio.to_thread(_replay_bytes, inputs)
        return totals

    before = await measures(projected, before_guidance)
    if not any(before[unit] >= bound for unit, bound in watermarks.items()):
        return None
    observation = {**{f"watermark_{unit}": bound for unit, bound in watermarks.items()},
                   **{f"before_{unit}": count for unit, count in before.items()}}
    if not eligible:
        return {"outcome": "no_eligible_cut", **observation}
    prefix = base.text + "\n\n" if base else ""
    sources = covered[len(base.source_message_ids):] if base else covered
    exact_pages = None
    if checkout is not None:
        from wairu.sessions.worktree_read_context import active_worktree_read_pages

        exact_pages = await asyncio.to_thread(
            active_worktree_read_pages, checkout, [*messages[:-1], *options["extra_messages"]], {m.id for m in sources},
        )
    text_policy = not worker and saved_text_reads_enabled(policy)
    matched_reads = {}
    if text_policy and receipts is not None and any(tool.name == SAVED_TEXT_READ_TOOL for tool in options.get("tools") or ()):
        matched_reads = await asyncio.to_thread(match_saved_text_reads, receipts, sources)
    digest = history_handoff_digest(covered)
    line_formats = (True, False) if "rolling_read_evidence" in policy else (False,)
    excerpt_sizes = ((96, 192), (32, 64)) if "bytes" in watermarks else ((96, 192),)
    declined = "compaction_unavailable"
    for (head_chars, tail_chars), line_evidence in product(excerpt_sizes, line_formats):
        text_roster = [matched_reads[msg.id] for msg in sources
                       if msg.id in matched_reads and len(msg.content) > head_chars + tail_chars][-MAX_SAVED_TEXT_READS:]
        try:
            text, _ = await asyncio.to_thread(
                _literal_extract, sources, MAX_HANDOFF_BYTES - len(prefix.encode()),
                head_chars=head_chars, tail_chars=tail_chars, native_calls=True, worker_evidence=worker, line_evidence=line_evidence,
                worktree_read_pages=exact_pages,
                saved_text_refs={entry["source"]: entry["ref"] for entry in text_roster},
            )
            cut = {"source_ids": ids, "source_digest": digest, "text": prefix + text}
            if worker:
                cut["retain_assignment"] = retain_assignment
            if exact_pages is not None:
                cut["exact_read_pages"] = len(exact_pages)
            if text_policy:
                cut["saved_text_reads"] = text_roster
            candidate = resolve_history_handoff(session, _handoff(cut))
        except (ValueError, ContextError):
            continue
        after = await measures([*messages[:candidate.start], candidate.message, *messages[candidate.end:]], after_guidance)
        if _reduces_pressure(before, after, watermarks):
            return {**cut, "outcome": "compacted", **observation,
                    **{f"after_{unit}": count for unit, count in after.items()}}
        declined = "no_reduction"
    return {"outcome": declined, **observation} if diagnose_skip else None
