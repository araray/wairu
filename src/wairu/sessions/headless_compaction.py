"""Compact settled history before a subsequent native tool request."""

import asyncio
import re

HEADLESS_COMPACTION_EVENT = "context.headless_compacted"
WORKER_COMPACTION_EVENT = "context.worker_compacted"
ROLLING_COMPACTION_EVENTS = (HEADLESS_COMPACTION_EVENT, WORKER_COMPACTION_EVENT)
_DIGEST = re.compile(r"[0-9a-f]{64}")
ROLLING_READ_EVIDENCE = 1
WORKTREE_ROLLING_READ_EVIDENCE = 2


def headless_compaction_policy(settings):
    if not isinstance(settings, dict) or "headless_threshold_tokens" not in settings:
        return None
    from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT

    policy = {"threshold_tokens": settings["headless_threshold_tokens"],
              "keep_recent": settings.get("keep_recent", DEFAULT_KEEP_RECENT),
              "rolling_read_evidence": ROLLING_READ_EVIDENCE}
    if not valid_headless_compaction_policy(policy):
        raise ValueError("Headless compaction needs a positive token threshold and a positive keep_recent")
    return policy


def valid_headless_compaction_policy(policy):
    if not isinstance(policy, dict):
        return False
    base = dict(policy)
    version = base.pop("rolling_read_evidence", ROLLING_READ_EVIDENCE)
    return (type(version) is int and version == ROLLING_READ_EVIDENCE
            and base.keys() == {"threshold_tokens", "keep_recent"}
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


def valid_rolling_cut(body, policy, previous, *, worker=False):
    fields = {"step", "store", "source_ids", "source_digest", "text", "outcome", "watermark_tokens",
              "before_tokens", "after_tokens"}
    if worker:
        fields.add("retain_assignment")
        if (type(body.get("retain_assignment")) is not bool
                or ((previous or {}).get("retain_assignment") and not body["retain_assignment"])):
            return False
    if policy.get("preserve_worktree_reads"):
        fields.add("exact_read_pages")
        if type(count := body.get("exact_read_pages")) is not int or not 0 <= count < 2**53:
            return False
    if body.keys() != fields or body["outcome"] != "compacted":
        return False
    before, after, watermark = (body[key] for key in ("before_tokens", "after_tokens", "watermark_tokens"))
    ids, digest, text, store = (body[key] for key in ("source_ids", "source_digest", "text", "store"))
    old = previous["source_ids"] if previous else []
    return (
        all(type(value) is int for value in (before, after, watermark))
        and watermark == policy["threshold_tokens"] <= before < 2**53 and 0 < after < before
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
        cut = await _prepare_cut(session, policy, current, receipts.opened["prompt"], request, options,
                                 worker=worker, checkout=checkout)
        if cut is not None:
            kind = WORKER_COMPACTION_EVENT if worker else HEADLESS_COMPACTION_EVENT
            await receipts.add(kind, str(step), step=step, store=store, **cut)
            current = receipts.rolling_cut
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


async def _prepare_cut(session, policy, current, task, request, options, *, worker=False, checkout=None):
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
    if len(ids) <= len(old) or ids[:len(old)] != old or task_index == len(messages):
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
    before = await counter.count_message_tokens([*projected, *feedback,
        Message(role=Role.USER, content=f"{before_guidance}\n\n{request}" if before_guidance else request),
    ])
    threshold = policy["threshold_tokens"]
    if before < threshold:
        return None
    prefix = base.text + "\n\n" if base else ""
    sources = covered[len(base.source_message_ids):] if base else covered
    exact_pages = None
    if checkout is not None:
        from wairu.sessions.worktree_read_context import active_worktree_read_pages

        exact_pages = await asyncio.to_thread(
            active_worktree_read_pages, checkout, [*messages[:-1], *options["extra_messages"]], {m.id for m in sources},
        )
    digest = history_handoff_digest(covered)
    formats = (True, False) if "rolling_read_evidence" in policy else (False,)
    for line_evidence in formats:
        try:
            text, _ = await asyncio.to_thread(
                _literal_extract, sources, MAX_HANDOFF_BYTES - len(prefix.encode()),
                head_chars=96, tail_chars=192, native_calls=True, worker_evidence=worker, line_evidence=line_evidence,
                worktree_read_pages=exact_pages,
            )
            cut = {"source_ids": ids, "source_digest": digest, "text": prefix + text}
            if worker:
                cut["retain_assignment"] = retain_assignment
            if exact_pages is not None:
                cut["exact_read_pages"] = len(exact_pages)
            candidate = resolve_history_handoff(session, _handoff(cut))
        except (ValueError, ContextError):
            continue
        after = await counter.count_message_tokens([
            *messages[:candidate.start], candidate.message, *messages[candidate.end:], *feedback,
            Message(role=Role.USER, content=f"{after_guidance}\n\n{request}" if after_guidance else request),
        ])
        if after < before:
            return {**cut, "outcome": "compacted", "watermark_tokens": threshold,
                    "before_tokens": before, "after_tokens": after}
    return None
