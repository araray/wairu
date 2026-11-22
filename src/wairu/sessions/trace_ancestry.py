"""Private links between verified handoff receipts and adapter preparation."""

from __future__ import annotations

import json
import re
import sqlite3

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.trace_context import _select_attempt

MAX_CUTS = 6
_KEY = re.compile(r"[a-f0-9]{32}")


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**63 - 1


def _identity(value):
    return isinstance(value, str) and _KEY.fullmatch(value) is not None


def validate_ancestry(value):
    if not isinstance(value, dict) or value.keys() != {"version", "identity", "coverage", "cuts"}:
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
            scope not in ("handoff", "turn")
            or (scope == "turn" and index != 0)
            or not all(
                _count(row[field], 1)
                for field in ("sequence", "source_sequence", "covered_messages")
            )
            or not _identity(row["source_turn"])
            or row["cause"] not in ("owner", "watermark", "rejection")
            or row["projection"] not in ("literal", "model")
            or (
                scope == "turn"
                and (row["cause"] != "rejection" or row["source_sequence"] >= row["sequence"])
            )
            or (previous is not None and row["sequence"] >= previous)
        ):
            raise ValueError("Invalid history cut provenance")
        previous = row["sequence"] if scope == "handoff" else None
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
    coverage = "unavailable"
    try:
        from llmcore.routing.context_manifest import handoff_context_identity
    except ImportError:
        handoff_context_identity = None
    try:
        with receipts.journal.transaction() as db:
            db.execute("BEGIN")
            retry = receipts.context_retry or {}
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
            {"version": 1, "identity": identity, "coverage": coverage, "cuts": rows}
        )
    except ValueError:
        return {"version": 1, "identity": None, "coverage": "unavailable", "cuts": []}


def inspect_ancestry(trace, selector: str) -> dict:
    number, attempt = _select_attempt(trace.get("provider_attempts", ()), selector)
    binding = next(
        (
            row["ancestry"]
            for row in trace.get("history_bindings", ())
            if row["attempt"] == attempt["attempt"]
        ),
        None,
    )
    provider = (attempt.get("context_manifest") or {}).get("history_handoff")
    if provider is not None and binding is not None and binding["identity"] is not None:
        matched = (
            provider["identity"] == binding["identity"]
            and bool(binding["cuts"])
            and (provider["end"] - provider["start"] == binding["cuts"][0]["covered_messages"])
        )
        state = "matched_at_adapter_input" if matched else "evidence_mismatch"
    elif provider is not None:
        state = "host_binding_unavailable"
    elif attempt.get("required_context_source") == "history_handoff":
        state = "refused_before_adapter"
    elif binding and "adapter_entered" not in attempt["phases"]:
        state = "adapter_entry_unobserved"
    elif binding:
        state = "producer_range_unavailable"
    else:
        state = "no_handoff_evidence"
    return {
        "provider_attempt": number,
        "host_attempt": attempt["attempt"],
        "route_ordinal": attempt["route_ordinal"],
        "state": state,
        "history_coverage": binding["coverage"] if binding else "unavailable",
        "cuts": binding["cuts"] if binding else [],
        "adapter_input": {k: provider[k] for k in ("start", "end", "position")}
        if provider
        else None,
    }


def format_ancestry(report: dict) -> str:
    attempt = report["provider_attempt"]
    lines = [f"Attempt {attempt} · {report['state'].replace('_', ' ')}"]
    if position := report["adapter_input"]:
        lines.append(
            f"Saved history [{position['start']}, {position['end']}) → prepared message {position['position']}"
        )
    lines.append(f"Receipt chain · {report['history_coverage']}")
    for cut in report["cuts"]:
        lines.append(
            f"  {cut['scope']} #{cut['sequence']} · {cut['cause']} · {cut['projection']} · "
            f"{cut['covered_messages']} messages · source {cut['source_turn']} #{cut['source_sequence']}"
        )
    return "\n".join(lines)
