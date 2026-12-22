"""Read-only terminal view of a conversation's recorded context decisions."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from wairu.sessions.coding_handoff import _event
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.context_retry_evidence import counted_context_input, native_context_api, native_context_api_label
from wairu.sessions.conversation_index import (
    INTERACTIVE_DARWIN_RECORDING,
    MIXED_INTERACTIVE_TURN,
    conversation_turn,
    pending_interactive_darwin_in,
    pending_interactive_in,
)
from wairu.sessions.journal import JournalWriter, UninitializedJournal, contract_digest

RECOVERY_OPTION = "--recovery"
_PRESSURE = {
    "compacted": "compacted",
    "below_watermark": "below watermark",
    "budget_unavailable": "usable window unavailable",
    "compaction_unavailable": "compaction unavailable",
    "no_closed_source": "no settled source",
    "no_eligible_cut": "no eligible history cut",
    "projection_limit_exceeded": "required history exceeds the handoff byte limit",
    "no_reduction": "candidate would not reduce input",
    "still_over_budget": "candidate still exceeds budget",
}
_SOURCES = {
    "history_handoff": "required history handoff",
    "request_guidance": "required instructions",
    "inline_images": "required images",
}
_TURN_SCOPE = f"""
    FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
    WHERE s.workspace=:workspace AND s.parent=:parent AND {MIXED_INTERACTIVE_TURN}
"""
_RECOVERY_EVENTS = """
    (e.kind IN ('attempt.not_sent', 'attempt.context_rejected', 'context.retry.prepared',
                'context.retry.stopped', 'feedback.compacted', 'context.interactive_compacted',
                'context.interactive_compaction_skipped', 'context.interactive_tokenizer_fallback')
     OR (e.kind='context.pressure' AND json_extract(e.body,'$.outcome')='compacted'))
"""


def _select_turn(db, workspace, parent, turn_id, *, darwin_only=False, latest=False):
    scope = {"workspace": workspace, "parent": parent, "darwin": INTERACTIVE_DARWIN_RECORDING}
    select = f"SELECT s.id,s.category {_TURN_SCOPE}"
    if darwin_only:
        return db.execute(f"{select} AND s.category=:darwin ORDER BY opening.rowid DESC LIMIT 1", scope).fetchone()
    if latest and turn_id is None:
        return conversation_turn(db, workspace, parent, include_darwin=True, prefer_pending=True)
    if turn_id is not None:
        row = db.execute(f"{select} AND s.id=:turn", {**scope, "turn": turn_id}).fetchone()
        if row is None:
            raise ValueError("Unknown recorded turn in this conversation.")
        return row
    pending = pending_interactive_in(db, workspace, parent) or pending_interactive_darwin_in(db, workspace, parent)
    if pending is not None:
        return db.execute(f"{select} AND s.id=:turn", {**scope, "turn": pending}).fetchone()
    row = db.execute(
        f"""{select} AND (s.category=:darwin OR EXISTS (
                SELECT 1 FROM events e WHERE e.stream=s.id AND {_RECOVERY_EVENTS}
            )) ORDER BY opening.rowid DESC LIMIT 1""", scope,
    ).fetchone()
    if row is None:
        row = db.execute(f"{select} ORDER BY opening.rowid DESC LIMIT 1", scope).fetchone()
    return row


def inspect_context_recovery(journal, workspace: str, parent: str, session_id: str, reference: str = "",
                             *, darwin_only=False, latest=False) -> str:
    """Select and replay one scoped turn and read its handoff in the same snapshot."""
    turn_id = None
    if reference:
        try:
            turn_id = UUID(reference).hex
        except ValueError:
            raise ValueError("Use /context --recovery [TURN_ID] with a complete recorded turn ID.") from None
    turn = observation = None
    sequence, handoff = 0, None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if stream := _select_turn(db, workspace, parent, turn_id, darwin_only=darwin_only, latest=latest):
                if stream["category"] == INTERACTIVE_DARWIN_RECORDING:
                    return _darwin_recovery(db, journal, workspace, parent, stream["id"])
                turn = CodingReceipts(journal, workspace, stream["id"], parent=parent)
                turn.load_in(db)
                session_id = turn.opened["llmcore_session_id"]
                if latest:
                    from wairu.sessions.context_observation import read_saved_context_in

                    observation = read_saved_context_in(db, workspace, parent, session_id, turn_id=turn.id)
            if not darwin_only:
                sequence, handoff = _event(db, workspace, parent, session_id)
    except (FileNotFoundError, UninitializedJournal):
        if turn_id is not None:
            raise ValueError("Unknown recorded turn in this conversation.") from None
    if darwin_only:
        return "Darwin context\nNo recorded Darwin turn in this conversation."
    if latest and turn is not None:
        report = _format_recovery(turn, sequence, handoff, heading="Last context · Lite")
        if observation:
            from wairu.repl.context_view import format_saved_context

            return report + "\n" + format_saved_context(*observation)
        return report + "\nNo prepared context measurement was saved for this turn."
    return _format_recovery(turn, sequence, handoff)


def _darwin_recovery(db, journal, workspace, parent, turn_id):
    from wairu.sessions.darwin_attempts import format_input_refusal
    from wairu.sessions.darwin_history import darwin_history_limits, darwin_history_rows
    from wairu.sessions.darwin_recording import DarwinRecording
    from wairu.sessions.recorded_provider import format_native_input

    turn = DarwinRecording(JournalWriter(journal, workspace, parent, INTERACTIVE_DARWIN_RECORDING, turn_id))
    turn.load_in(db)
    state = "archived" if turn.abandoned else "pending" if turn.pending else "settled"
    rows = ["Context recovery · Darwin", f"Turn {turn_id} · {state} · receipt {turn.writer.tail}"]
    config = turn.opening.get("darwin_config", {})
    rows.extend(darwin_history_rows(
        darwin_history_limits(config), retry_iterations=turn.history_retry_iterations,
        finalize_retry_iterations=turn.synthesis_retry_iterations,
        preserve_repeated_results=turn.preserves_repeated_retry_results,
    ))
    if dialogue := turn.opening.get("prior_dialogue"):
        rows.append(f"Bound prior dialogue · {dialogue['bytes']:,} bytes")
    totals = turn.native_input_summary()
    if totals is not None and (context := turn.last_native_input()):
        rows.append(_input_sample("Prepared wire input", context))
        rows.append(format_native_input(context["estimate"]))
        rows.append(f"Measured input · {totals['measured_attempts']:,}/{totals['recorded_attempts']:,} attempts "
                    f"· {totals['input_bytes']:,} B · {totals['estimated_input_tokens']:,} estimated tokens")
        peak = totals["peak"]
        if peak["attempt"] != context["attempt"]:
            rows.append(_input_sample("Peak estimated input", peak))
            rows.append(format_native_input(peak["estimate"]))
    else:
        rows.append("No prepared wire input is recorded for this turn.")
    if proof := turn.last_input_preflight():
        rows.append(f"Request #{proof['attempt']} · {proof['phase'].replace('_', ' ')} · receipt {proof['sequence']}")
        rows.append(format_input_refusal(proof["rejection"]))
    if retry := turn.history_retry_status():
        label = "Shorter synthesis" if retry["phase"] == "finalize" else "Shorter history"
        source = f"{label} · request #{retry['attempt']} · receipt {retry['sequence']}"
        if attempt := retry.get("retry_attempt"):
            rows.extend((source, f"Replacement request #{attempt} · {retry['outcome']}"))
        else:
            rows.extend((source, "Replacement awaiting recovery"))
    if pending := turn.unconfirmed_provider_attempt:
        rows.append(f"Request #{pending} is awaiting a verified model result.")
    rows.append(f"Full receipt status · wairu turn show {turn_id}")
    return "\n".join(rows)


def _input_sample(label, context):
    phase = _text(context.get("phase")).replace("_", " ")
    instance = _text(context.get("configured_instance") or context.get("provider"))
    route = f"{instance}:{_text(context.get('model'))}"
    return (f"{label} · {route} · {phase} · request #{context['attempt']} "
            f"· {context['outcome']} · receipt {context['sequence']}")


def _text(value, fallback="unavailable") -> str:
    if not isinstance(value, str) or not value:
        return fallback
    return "".join(char if char.isprintable() else " " for char in value[:240])


def _counts(values, *fields):
    if not isinstance(values, Mapping):
        return ""
    return " · ".join(
        f"{label} {value:,}" for key, label in fields
        if type(value := values.get(key)) is int and value >= 0
    )


def _estimate(values):
    return _counts(values, ("source_tokens", "source tokens"), ("handoff_tokens", "handoff tokens"))


def _turn_rows(turn):
    state = "archived" if turn.archived else "settled" if turn.closed else "pending"
    yield f"Turn {turn.id} · {state} · receipt {turn.tail}"
    if pin := turn.active_handoff:
        yield f"Bound history handoff · revision {pin['sequence']}"
    if pressure := turn.context_pressure:
        outcome = _PRESSURE.get(pressure["outcome"], "decision recorded")
        yield f"Automatic compaction · {outcome} · receipt {pressure['sequence']}"
        counts = _counts(pressure, ("before_tokens", "before"), ("after_tokens", "candidate"),
                         ("watermark_tokens", "watermark"))
        ceiling = _counts(pressure.get("budget", {}), ("prompt_tokens_available", "usable"))
        if counts or ceiling:
            yield "Local token estimates · " + " · ".join(part for part in (counts, ceiling) if part)
        if counts := _counts(pressure, ("before_bytes", "before"), ("after_bytes", "candidate"),
                            ("watermark_bytes", "watermark")):
            yield f"Local byte estimates · {counts}"
    if turn.opened.get("interactive_compaction"):
        from wairu.sessions.headless_compaction import describe_rolling_compaction, describe_tokenizer_fallback

        yield from (f"Active-turn compaction · {describe_rolling_compaction(decision)}"
                    for decision in (turn.rolling_cut, turn.rolling_skip) if decision)
        if fallback := turn.rolling_tokenizer_fallback:
            yield f"Serving tokenizer fallback · {describe_tokenizer_fallback(fallback)}"
        if offload := next((item for item in reversed(turn.offloaded_feedback.values()) if item.get("serving")), None):
            from wairu.sessions.tool_outcomes import feedback_offload_metadata, format_feedback_offload

            if metadata := feedback_offload_metadata(offload):
                yield f"Serving feedback · step {offload['step'] + 1} · {format_feedback_offload(metadata)} · receipt {offload['sequence']}"
    if preflight := turn.last_preflight:
        source = _SOURCES.get(preflight.get("context_source"), "required native tool feedback")
        yield (f"Local preflight · step {preflight['step'] + 1} · {source} · request not sent"
               f" · receipt {turn.last_preflight_sequence}")
        yield (f"Required {preflight['required_input_tokens']:,} tokens · "
               f"available {preflight['available_input_tokens']:,} tokens")
        if sequence := turn.compact_sequences.get(preflight["step"]):
            yield f"Shortened tool feedback recorded · receipt {sequence}"
    if rejected := turn.last_context_rejection:
        proof = rejected["rejection"]
        if rejected.get("request_not_sent"):
            counted = counted_context_input(proof)
            limit = ("mandatory input" if "preparation_source" in proof else
                     "input window" if "input_limit" in proof else "image limit")
            label = "Provider input count · generation not sent" if counted else f"Local {limit} · request not sent"
        else:
            counted = None
            label = "Provider rejected context"
        route = f"{_text(proof.get('instance'))}:{_text(proof.get('model'))}"
        api_label = native_context_api_label(native_context_api(proof))
        api = f" · {api_label}" if api_label else ""
        yield f"{label} · {route}{api} · step {rejected['step'] + 1} · receipt {rejected['sequence']}"
        token_label = "mandatory message tokens" if "preparation_source" in proof else "estimated input tokens"
        counts = _counts(proof, ("input_tokens", token_label), ("context_window", "window"),
                         ("input_limit", "available input tokens"),
                         ("input_bytes", "input bytes"), ("image_count", "images"), ("image_encoded_bytes", "image bytes"))
        if counted:
            counts = f"{counted:,} provider-counted input tokens · {counts}"
        if counts:
            yield "Prepared input · " + counts
    if turn.max_context_retries > 1:
        yield f"Context retry allowance · {turn.context_retry_count} of {turn.max_context_retries} used"
    if retry := turn.context_retry:
        settled = "settled" if retry["step"] in turn.steps else "prepared"
        changes = []
        if "target" in retry:
            changes.append(_text(retry["target"]))
        elif "active_handoff" in retry:
            counts = _counts(retry["active_handoff"], ("after_bytes", "projected bytes"), ("after_tokens", "estimated tokens"))
            changes.append(f"shorter active history · {counts}")
        elif "handoff" in retry:
            changes.append("shorter history · " + _estimate(retry["handoff"].get("estimate", {})))
        if "feedback" in retry:
            count = len(retry["feedback"])
            changes.append(f"shortened tool feedback · {count:,} {'result' if count == 1 else 'results'}")
        yield (f"Context retry · {settled} · {' · '.join(changes)} · receipt {retry['sequence']}"
               f" · from rejection {retry['rejection_sequence']}")
    if stop := turn.context_retry_stop:
        boundary = " · retry request not sent" if stop.get("not_sent") else ""
        yield f"Context retry stopped · receipt {stop['sequence']}{boundary}"
        yield _text(stop["reason"], "Stop reason unavailable")
    if turn.inflight is not None and state == "pending":
        yield f"Step {turn.inflight + 1} is awaiting a verified model result."
    if (state == "pending" and turn.inflight is None and not turn.context_retry_stop
            and not turn.archive_request and not turn.cancelled and any(
                event and event["step"] not in turn.steps for event in (turn.last_preflight, turn.last_context_rejection)
            )):
        yield f"If the original host exited, use /resume-turn or wairu run --resume-turn {turn.id}."
    yield f"Full receipt status · wairu turn show {turn.id}"


def _format_recovery(turn, sequence, handoff, *, heading="Context recovery"):
    rows = [heading]
    if turn:
        rows.extend(_turn_rows(turn))
    if handoff:
        parts = [f"Published history handoff · revision {sequence}"]
        if isinstance(handoff.get("source_ids"), list):
            parts.append(f"{len(handoff['source_ids']):,} source messages")
        if estimate := _estimate(handoff.get("estimate", {})):
            parts.append("local estimate · " + estimate)
        pin = turn.active_handoff if turn else None
        if turn and (turn.context_retry_handoff or {}).get("handoff") == handoff:
            parts.append("published from this retry")
        elif pin and pin["proposal"] == contract_digest(handoff):
            parts.append("bound to this turn")
        rows.append(" · ".join(parts))
    elif not turn:
        rows.append("No recorded context decisions or published handoff for this conversation.")
    if turn and not any((turn.context_pressure, turn.rolling_cut, turn.rolling_skip, turn.last_preflight, turn.last_context_rejection,
                         turn.context_retry_stop, turn.active_handoff)):
        rows.append("This turn has no recorded context decision.")
    return "\n".join(rows)
