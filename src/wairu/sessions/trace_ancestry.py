"""Private links between verified handoff receipts and adapter preparation."""

from __future__ import annotations

import json
import re
import sqlite3

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.trace_context import _select_attempt

MAX_CUTS = 6
_KEY = re.compile(r"[a-f0-9]{32}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
ACTIVE_ANCESTRY = "active_history_ancestry"
ACTIVE_BINDINGS = "active_history_bindings"
LOCAL_ANCESTRY = "local_history_ancestry"
LOCAL_BINDINGS = "local_history_bindings"


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**63 - 1


def _identity(value):
    return isinstance(value, str) and _KEY.fullmatch(value) is not None


def projection_digest(body):
    """Bind the exact projected text and its original transcript interval."""
    return contract_digest({key: body[key] for key in ("text", "source_ids", "source_digest")})


def validate_ancestry(value, *, local_scope=None):
    extras = {"projection_sha256", "request_projection_sha256"}
    if not isinstance(value, dict) or value.keys() - extras != {"version", "identity", "coverage", "cuts"}:
        raise ValueError("Invalid history ancestry shape")
    rows = value["cuts"]
    coverage = value["coverage"]
    if (
        not _count(value["version"], 1)
        or value["version"] != 1
        or (value["identity"] is not None and not _identity(value["identity"]))
        or coverage not in ("complete", "bounded", "unavailable")
        or not isinstance(rows, list)
        or len(rows) > MAX_CUTS
        or (not rows and (coverage != "unavailable" or value["identity"] is not None))
        or (coverage == "bounded" and len(rows) != MAX_CUTS)
        or any(value["identity"] is None or not isinstance(value[key], str) or not _SHA256.fullmatch(value[key])
               for key in extras & value.keys())
        or ("request_projection_sha256" in value and (
            "projection_sha256" not in value or value["projection_sha256"] == value["request_projection_sha256"]
        ))
    ):
        raise ValueError("Invalid history ancestry coverage")
    previous = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != {
            "scope",
            "sequence",
            "source_turn",
            "source_sequence",
            "covered_messages",
            "cause",
            "projection",
        }:
            raise ValueError("Invalid history cut shape")
        scope = row["scope"]
        if (
            scope not in ((local_scope,) if local_scope else ("handoff", "turn"))
            or (scope == "turn" and index != 0)
            or not all(
                _count(row[field], 1)
                for field in ("sequence", "source_sequence", "covered_messages")
            )
            or not _identity(row["source_turn"])
            or row["cause"] not in ("owner", "watermark", "rejection", "refresh")
            or row["projection"] not in ("literal", "model")
            or (
                scope == "turn"
                and (row["cause"] != "rejection" or row["source_sequence"] >= row["sequence"])
            )
            or (local_scope and (row["cause"] == "owner" or row["projection"] != "literal"
                                 or row["source_sequence"] >= row["sequence"]))
            or (row["cause"] == "refresh" and local_scope != "local")
            or (previous is not None and row["sequence"] >= previous)
        ):
            raise ValueError("Invalid history cut provenance")
        previous = row["sequence"] if local_scope or scope == "handoff" else None
    return value


def _row(db, receipts, scope, sequence, body):
    source, through = body["source_turn"], body["through_seq"]
    category = receipts.stream_category
    event = db.execute(
        """SELECT e.kind, e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=?
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
        (through, source, receipts.workspace, receipts.parent, category),
    ).fetchone()
    if category == "swarm-turn" and event is not None:
        opening = json.loads(event["body"])
        if (
            event["kind"] != "turn.opened" or through != 1 or scope != "handoff"
            or (body.get("automatic") or {}).get("turn") != source
            or opening.get("llmcore_session_id") != receipts.worker.session
            or any(opening.get("worker", {}).get(field) != receipts.opened["worker"][field]
                   for field in ("batch", "member", "origin"))
            or opening.get("compaction") != receipts.opened.get("compaction")
        ):
            raise ValueError("The handoff refers to another worker or admission")
    elif event is None or event["kind"] not in ("turn.closed", "attempt.context_rejected"):
        raise ValueError("The source journal receipt is unavailable")
    if body["source_session"] != receipts.opened["llmcore_session_id"]:
        raise ValueError("The handoff refers to another conversation")
    if scope == "turn" and source != receipts.id:
        raise ValueError("The retry belongs to another turn")
    cause = (
        "rejection"
        if event["kind"] == "attempt.context_rejected"
        else ("watermark" if body.get("automatic") else "owner")
    )
    projection = "model" if (body.get("summary") or {}).get("projection") == "model" else "literal"
    return {
        "scope": scope,
        "sequence": sequence,
        "source_turn": source,
        "source_sequence": through,
        "covered_messages": len(body["source_ids"]),
        "cause": cause,
        "projection": projection,
    }


def record_ancestry(receipts, key: bytes) -> dict:
    """Read the selected chain in one scoped journal snapshot, without copying its prompts."""
    from wairu.sessions.coding_handoff import _event, _handoff

    rows = []
    identity = None
    projection = {}
    coverage = "unavailable"
    try:
        from llmcore.routing.context_manifest import handoff_context_identity
    except ImportError:
        handoff_context_identity = None
    try:
        with receipts.journal.transaction() as db:
            db.execute("BEGIN")
            retry = receipts.context_retry_handoff or {}
            if body := retry.get("handoff"):
                scope, sequence, pin = "turn", retry["sequence"], None
            else:
                scope, body = "handoff", None
                pin = receipts.active_handoff
                sequence = pin["sequence"] if pin else 0
            newer_sources = None
            while sequence and len(rows) < MAX_CUTS:
                if body is None:
                    _, body = _event(
                        db,
                        receipts.workspace,
                        receipts.parent,
                        receipts.opened["llmcore_session_id"],
                        sequence=sequence,
                    )
                    if body is None or contract_digest(body) != pin["proposal"]:
                        raise ValueError("The history handoff receipt changed")
                sources = body["source_ids"]
                if (
                    not isinstance(sources, list)
                    or not sources
                    or (
                        newer_sources is not None
                        and (
                            len(sources) > len(newer_sources)
                            or (
                                len(sources) == len(newer_sources)
                                and rows[-1]["cause"] != "rejection"
                            )
                            or any(
                                old != new for old, new in zip(sources, newer_sources, strict=False)
                            )
                        )
                    )
                ):
                    raise ValueError("The cut does not extend its preceding source interval")
                row = _row(db, receipts, scope, sequence, body)
                if not rows and handoff_context_identity is not None:
                    identity = handoff_context_identity(key, _handoff(body))
                    if identity is not None and (receipts.stream_category == "swarm-turn"
                                                 or receipts.opened.get("summary_source_history") is True
                                                 or receipts.opened.get("prior_live_source_turns")):
                        projection["projection_sha256"] = projection_digest(body)
                previous = body["previous_sequence"]
                digest = body["previous"]
                if (
                    not _count(previous)
                    or (scope == "handoff" and previous >= sequence)
                    or bool(previous) != bool(digest)
                ):
                    raise ValueError("Invalid preceding history handoff receipt")
                rows.append(row)
                newer_sources = sources
                sequence, pin, scope, body = previous, {"proposal": digest}, "handoff", None
            if rows:
                coverage = "bounded" if sequence else "complete"
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        sqlite3.Error,
        UninitializedJournal,
    ):
        pass
    try:
        return validate_ancestry(
            {"version": 1, "identity": identity, "coverage": coverage, "cuts": rows, **projection}
        )
    except ValueError:
        return {"version": 1, "identity": None, "coverage": "unavailable", "cuts": []}


def record_local_ancestry(receipts, key: bytes, cut, handoff, *, active=False) -> dict:
    """Snapshot a projection and its bounded predecessors in the owning turn."""
    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.headless_compaction import (
        HEADLESS_COMPACTION_EVENT, INTERACTIVE_COMPACTION_EVENT, WORKER_COMPACTION_EVENT,
    )

    unavailable = {"version": 1, "identity": None, "coverage": "unavailable", "cuts": []}
    category = receipts.stream_category
    rolling_event = (INTERACTIVE_COMPACTION_EVENT if active else
                     WORKER_COMPACTION_EVENT if category == "swarm-turn" else HEADLESS_COMPACTION_EVENT)
    field = "active_handoff" if active else "handoff"
    scope = "active" if active else "local"
    try:
        from llmcore.routing.context_manifest import handoff_context_identity

        selected = cut if active else cut.get(field, cut)
        store = selected.get("store", selected.get("storage"))
        if not isinstance(store, str) or _handoff(selected) != handoff:
            return unavailable
        with receipts.journal.transaction() as db:
            db.execute("BEGIN")
            if not db.execute(
                "SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category=? AND tail>=?",
                (receipts.id, receipts.workspace, receipts.parent, category, cut["sequence"]),
            ).fetchone():
                return unavailable
            events = db.execute(
                """SELECT seq, kind, body FROM events WHERE stream=? AND seq<=? AND
                   (kind=? OR (kind='context.retry.prepared' AND json_type(body, ?)='object'))
                   ORDER BY seq DESC LIMIT ?""",
                (receipts.id, cut["sequence"], rolling_event, f"$.{field}", MAX_CUTS + 1),
            ).fetchall()
            rows = []
            newer = None
            for event in events[:MAX_CUTS]:
                sequence = event["seq"]
                record = json.loads(event["body"])
                retry = event["kind"] == "context.retry.prepared"
                decision = record[field] if retry else record
                if newer is None and (sequence != cut["sequence"] or record["step"] != cut["step"]
                                      or _handoff(decision) != handoff):
                    return unavailable
                ids = decision["source_ids"]
                if (not isinstance(ids, list) or not ids
                        or (active and decision["task_id"] != selected["task_id"])
                        or decision.get("store", decision.get("storage")) != store
                        or (newer is not None and (
                            newer[:len(ids)] != ids or (newer == ids and rows[-1]["cause"] == "watermark")
                        ))):
                    return unavailable
                step = record["step"]
                source = record["rejection_sequence"] if retry else receipts.step_sequences[step - 1]
                proof = db.execute(
                    "SELECT kind, body FROM events WHERE stream=? AND seq=? AND seq<?",
                    (receipts.id, source, sequence),
                ).fetchone()
                if proof is None:
                    return unavailable
                proof_body = json.loads(proof["body"])
                if retry:
                    if proof["kind"] != "attempt.context_rejected" or proof_body.get("step") != step:
                        return unavailable
                    if not active and (decision.get("through_seq") != source or decision.get("source_turn") != receipts.id
                                       or decision.get("source_session") != receipts.opened["llmcore_session_id"]):
                        return unavailable
                elif (proof["kind"] not in ("attempt.settled", "attempt.reconciled")
                      or proof_body.get("step") != step - 1
                      or proof_body.get("history") != receipts.steps[step - 1]["history"]
                      or (active and proof_body.get("history") != decision["history"])):
                    return unavailable
                rows.append({
                    "scope": scope, "sequence": sequence, "source_turn": receipts.id,
                    "source_sequence": source, "covered_messages": len(ids),
                    "cause": "rejection" if retry else "refresh" if decision.get("retired_read_sources") else "watermark",
                    "projection": "literal",
                })
                newer = ids
        if rows:
            identity = handoff_context_identity(key, handoff)
            retirement = (getattr(receipts, "coding_rolling_policy", None) or {}).get("retire_stale_sources")
            projection = ({"projection_sha256": projection_digest(selected)}
                          if identity is not None and (category == "swarm-turn" or retirement) else {})
            return validate_ancestry({"version": 1, "identity": identity, **projection,
                                      "coverage": "bounded" if len(events) > MAX_CUTS else "complete",
                                      "cuts": rows}, local_scope=scope)
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError, sqlite3.Error, UninitializedJournal):
        pass
    return unavailable


def _inspect_binding(trace, attempt, *, active=False):
    source = "active_history_handoff" if active else "history_handoff"
    bindings = trace.get(ACTIVE_BINDINGS, ()) if active else (
        *trace.get(LOCAL_BINDINGS, ()), *trace.get("history_bindings", ()),
    )
    binding = next(
        (
            row["ancestry"]
            for row in bindings
            if row["attempt"] == attempt["attempt"]
        ),
        None,
    )
    provider = (attempt.get("context_manifest") or {}).get(source)
    if provider is not None and binding is not None and binding["identity"] is not None:
        matched = (
            provider["identity"] == binding["identity"]
            and bool(binding["cuts"])
            and (provider["end"] - provider["start"] == binding["cuts"][0]["covered_messages"])
        )
        state = "matched_at_adapter_input" if matched else "evidence_mismatch"
    elif provider is not None:
        state = "host_binding_unavailable"
    elif attempt.get("required_context_source") == source:
        state = "refused_before_adapter"
    elif binding and "adapter_entered" not in attempt["phases"]:
        state = "adapter_entry_unobserved"
    elif binding:
        state = "producer_range_unavailable"
    else:
        state = "no_handoff_evidence"
    return {
        "state": state,
        "history_coverage": binding["coverage"] if binding else "unavailable",
        "cuts": binding["cuts"] if binding else [],
        "adapter_input": {k: provider[k] for k in ("start", "end", "position")}
        if provider
        else None,
    }


def inspect_ancestry(trace, selector: str) -> dict:
    number, attempt = _select_attempt(trace.get("provider_attempts", ()), selector)
    prior = _inspect_binding(trace, attempt)
    active = _inspect_binding(trace, attempt, active=True)
    return {"provider_attempt": number, "host_attempt": attempt["attempt"], "route_ordinal": attempt["route_ordinal"],
            **prior, **({"active_history": active} if active["state"] != "no_handoff_evidence" else {})}


def _format_binding(report, label, range_label):
    lines = [f"{label} · {report['state'].replace('_', ' ')}"]
    if position := report["adapter_input"]:
        lines.append(
            f"{range_label} [{position['start']}, {position['end']}) → prepared message {position['position']}"
        )
    lines.append(f"Receipt chain · {report['history_coverage']}")
    for cut in report["cuts"]:
        lines.append(
            f"  {cut['scope']} #{cut['sequence']} · {cut['cause']} · {cut['projection']} · "
            f"{cut['covered_messages']} messages · source {cut['source_turn']} #{cut['source_sequence']}"
        )
    return lines


def format_ancestry(report: dict) -> str:
    label = f"Attempt {report['provider_attempt']}"
    active = report.get("active_history")
    if active and report["state"] == "no_handoff_evidence":
        lines = [label]
    else:
        lines = _format_binding(report, f"{label} · Conversation history" if active else label, "Saved history")
    if active:
        lines.extend(_format_binding(active, "Active-turn history", "Saved active history"))
    return "\n".join(lines)
