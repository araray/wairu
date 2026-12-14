"""Export a closed council decision independently of its model conversation."""

from __future__ import annotations

import html
import json
import re
from uuid import UUID

from wairu.sessions.council_catalog import VLLM_IDENTITY
from wairu.sessions.council_consultation import CONSULTATION_SCHEMA, EXPLANATIONS, bounded_findings
from wairu.sessions.council_decision import (
    COUNCIL_STOP_TEXT,
    METHODS,
    STABLE_ROUND_STOP,
    quorum_explanation,
    sealed_quorum_evidence,
    sealed_recommendation_sensitivity,
    sensitivity_explanation,
)
from wairu.sessions.council_sources import RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY
from wairu.sessions.journal import contract_digest
from wairu.sessions.provider_failure import format_provider_failure, valid_provider_failure
from wairu.sessions.spending import BUDGET_ADMISSION_BUSY, format_usd
from wairu.sessions.usage import TokenDetails

_SCHEMA = "wairu.council.memo.v1"
_OUTCOMES = {"advisory", "unresolved", "ended"}
_SEAT_STATES = {
    "voted", "abstained", "failed", "timed_out", "identity_unknown", "route_mismatch",
    "destination_changed", "budget_denied", "budget_unconfirmed", "invalid_ballot",
    BUDGET_ADMISSION_BUSY,
    "pool_changed", "schedule_release_failed", "schedule_denied",
}
_CITATION_FIELDS = {"rationale", "strongest_objection", "verification"}
_VOTE_TEXT = ("rationale", "strongest_objection", "verification")
_WINDOW_SOURCES = {
    "provider_catalog": "provider model catalog",
    "provider_cache": "cached provider window",
    "configured_fallback": "configured fallback",
    "model_card": "model card",
    "default_fallback": "adapter default fallback",
    "adapter_limit": "adapter limit",
    "guarded_input": "admitted input limit",
    "provider_tokenizer": "serving tokenizer",
}
_WINDOW_DISCOVERY = {
    "advertised": "catalog supplied the window",
    "unavailable": "model discovery failed",
    "missing_model": "catalog omitted the model",
    "missing_window": "catalog omitted the window",
    "not_requested": "model discovery skipped",
}


def recorded_context_rejection(record):
    """Project the known preflight fields without carrying provider error text."""
    context = record.get("context_rejection")
    if not isinstance(context, dict):
        return None
    window = context.get("context_window")
    if type(window) is not int or window <= 0:
        return None
    required, allowed = context.get("required_input_tokens"), context.get("input_token_allowance")
    reported = context.get("reported_tokens")
    result = {"context_window": window}
    if type(required) is int and type(allowed) is int and required > allowed >= 0:
        result.update(required_input_tokens=required, input_token_allowance=allowed)
    elif type(reported) is int and reported > 0:
        result["reported_tokens"] = reported
    else:
        return None
    if context.get("stage") == "preparation":
        result["stage"] = "preparation"
    if isinstance(evidence := context.get("window_evidence"), dict):
        source, discovery = evidence.get("source"), evidence.get("discovery")
        if (type(evidence.get("tokens")) is int and evidence["tokens"] == window
                and isinstance(source, str) and source in _WINDOW_SOURCES
                and isinstance(discovery, str) and discovery in _WINDOW_DISCOVERY):
            result["window_evidence"] = {"tokens": window, "source": source, "discovery": discovery}
    return result


def context_rejection_lines(context):
    if not context:
        return []
    if "required_input_tokens" in context:
        detail = (f"{context['required_input_tokens']:,} required input tokens · "
                  f"{context['input_token_allowance']:,} input allowance")
    else:
        detail = f"{context['reported_tokens']:,} measured input tokens"
    label = "Context preparation" if context.get("stage") == "preparation" else "Context preflight"
    lines = [f"{label} · {detail} · {context['context_window']:,} window · generation skipped"]
    if evidence := context.get("window_evidence"):
        source, discovery = evidence["source"], evidence["discovery"]
        lines.append(f"Window source · {_WINDOW_SOURCES[source]} · {_WINDOW_DISCOVERY[discovery]}")
        if discovery == "unavailable" and source != "provider_tokenizer":
            lines.append("Check provider model discovery or narrow the brief. Configure a fallback using a verified deployment limit.")
        elif source == "default_fallback":
            lines.append("Verify the deployment window before configuring a larger fallback.")
    return lines


def recorded_context_refit(record):
    refit = record.get("context_refit")
    if not isinstance(refit, dict):
        return None
    previous, fitted = refit.get("previous_output_tokens"), refit.get("refitted_output_tokens")
    if type(previous) is not int or type(fitted) is not int or not 0 < fitted < previous:
        return None
    refusal = recorded_context_rejection({"context_rejection": refit})
    if refusal is None or "required_input_tokens" not in refusal:
        return None
    return {**refusal, "previous_output_tokens": previous, "refitted_output_tokens": fitted}


def context_refit_line(refit):
    return (f"Generation reserve refitted · {refit['previous_output_tokens']:,} to "
            f"{refit['refitted_output_tokens']:,} tokens after a local refusal")


TOKENIZER_PREFLIGHT_ISSUES = {
    "seat_budget_expired": "Serving tokenizer exceeded its share of the seat deadline. Used the local estimate.",
    "skipped_by_seat_budget": "Skipped the serving tokenizer under the seat deadline. Used the local estimate.",
}


def recorded_tokenizer_preflight(record):
    context = record.get("request_context")
    if isinstance(context, dict) and context.get("basis") == "local_estimate":
        status = context.get("tokenizer_preflight")
        if isinstance(status, str) and status in TOKENIZER_PREFLIGHT_ISSUES:
            return status
    return None


COMPLETION_ISSUES = {
    "output_limit": "Provider reported a token limit before returning a valid reply",
    "output_budget_exceeded": "Provider-reported generation exceeded the admitted token budget",
    "empty_response": "Provider returned no response text",
    "citation_required": "Vote omitted a required verified rationale citation",
    "citation_coverage_required": "Vote omitted required passages from its rationale citations",
    "invalid_citation": "Vote included an invalid source citation",
    "invalid_ballot_format": "Reply could not be read as a ballot with the requested fields and choice",
    "ballot_length_limit": "A ballot explanation exceeded its configured character limit",
    "ballot_citation_limit": "A ballot exceeded its configured number of citations",
    "invalid_findings_format": "Reply did not contain one valid finding for each requested deliverable",
    "finding_citation_required": "Reply omitted a required finding citation",
    "invalid_finding_citation": "A finding included an invalid source citation",
}
_CITATION_REJECTIONS = {
    "invalid_list": "Use an array with at most twelve citations.",
    "invalid_fields": "Provide field, entry_id and quote. Include offset only when needed.",
    "invalid_line_fields": "Provide field, entry_id and the displayed line number.",
    "invalid_field": "Cite the rationale, strongest objection or verification field.",
    "unavailable_passage": "Use an entry ID from the supplied passages.",
    "invalid_offset": "Use a nonnegative UTF-8 byte offset within the passage.",
    "invalid_line": "Use the number of a nonblank row in this admitted passage.",
    "unverified_quote": "Copy exact text from the passage. Give a byte offset for repeated text.",
    "duplicate_citation": "Include each citation for this field only once.",
}


def missing_rationale_citation_ids(record):
    items = record.get("missing_rationale_citations")
    if isinstance(items, list) and all(isinstance(item, str) and re.fullmatch(r"[a-f0-9]{64}", item) for item in items):
        return items
    return []


def recorded_citation_rejection(record):
    value = record.get("citation_rejection")
    if not isinstance(value, dict) or value.keys() != {"reason", "citation"}:
        return None
    reason, number = value["reason"], value["citation"]
    if not isinstance(reason, str) or reason not in _CITATION_REJECTIONS:
        return None
    if reason == "invalid_list":
        return value if number is None else None
    return value if type(number) is int and 1 <= number <= 12 else None


def format_citation_rejection(record):
    if issue := recorded_citation_rejection(record):
        hint = _CITATION_REJECTIONS[issue["reason"]]
        return f"Citation {issue['citation']} rejected. {hint}" if issue["citation"] else hint


def recorded_citation_offset_corrections(record):
    corrections = record.get("citation_offset_corrections")
    fields = {"citation", "supplied_offset", "resolved_offset"}
    if not isinstance(corrections, list) or len(corrections) > 12 or any(
        not isinstance(row, dict) or row.keys() != fields
        or any(type(value) is not int or value < 0 for value in row.values())
        or not 1 <= row["citation"] <= 12 or row["supplied_offset"] == row["resolved_offset"]
        for row in corrections
    ):
        return []
    return corrections


def format_citation_offset_corrections(record):
    return [f"Citation {row['citation']} byte offset corrected from {row['supplied_offset']} to {row['resolved_offset']}"
            for row in recorded_citation_offset_corrections(record)]


def recorded_citation_entry_corrections(record):
    corrections = record.get("citation_entry_corrections")
    keys = ("supplied_entry_id", "resolved_entry_id")
    if not isinstance(corrections, list) or len(corrections) > 12 or any(
        not isinstance(row, dict) or row.keys() != {"citation", *keys}
        or type(row["citation"]) is not int or not 1 <= row["citation"] <= 12
        or any(not isinstance(row[key], str) or not re.fullmatch(r"[0-9a-f]{64}", row[key]) for key in keys)
        or row[keys[0]] == row[keys[1]]
        for row in corrections
    ):
        return []
    return corrections


def format_citation_entry_corrections(record):
    return [f"Citation {row['citation']} matched a different granted passage in the same source revision"
            for row in recorded_citation_entry_corrections(record)]


def closed_council_row_in(db, workspace: str, council_id: str):
    return db.execute(
        """SELECT e.seq, e.kind, e.body FROM streams AS s JOIN events AS e ON e.stream=s.id AND e.seq=s.tail
           WHERE s.workspace=? AND s.category='council' AND s.id=? AND e.kind='council.closed'""",
        (workspace, council_id),
    ).fetchone()


def read_council_memo(journal, workspace: str, council_id: str, *, shareable: bool = False,
                      conversation: str | None = None) -> dict:
    identifier = None
    if council_id != "latest":
        try:
            identifier = UUID(council_id).hex
        except (ValueError, AttributeError):
            raise ValueError("Supply a recorded council ID") from None
    elif not conversation:
        raise ValueError("Supply a recorded council ID or use latest with a conversation.")
    with journal.transaction() as db:
        db.execute("BEGIN")
        if identifier is None:
            from wairu.sessions.council_history import latest_council_decision_in

            identifier = latest_council_decision_in(db, workspace, conversation)
            if identifier is None:
                raise ValueError("No closed council decision belongs to this conversation.")
        row = closed_council_row_in(db, workspace, identifier)
        if row is None:
            raise ValueError("A memo export requires a closed council in this workspace")
        memo = json.loads(row["body"])
        if shareable and memo.get("schema") == CONSULTATION_SCHEMA:
            raise ValueError("Use a private memo for Council consultation findings.")
        if shareable and memo.get("stop_reason") != STABLE_ROUND_STOP:
            seals = [(e["seq"], json.loads(e["body"])) for e in db.execute(
                "SELECT seq, body FROM events WHERE stream=? AND seq<? AND kind='round.sealed' ORDER BY seq",
                (identifier, row["seq"]),
            )]
        else:
            events = list(journal.replay_in(db, workspace, "council", identifier, through=row["seq"]))
            seals = [(e["seq"], e["body"]) for e in events if e["kind"] == "round.sealed"]
    if memo.get("schema") == CONSULTATION_SCHEMA:
        from wairu.sessions.council_review import CouncilReview

        saved = CouncilReview(identifier, events)
        if not saved.opened.get("consultation") or memo.get("council_id") != identifier:
            raise ValueError("Invalid private Council consultation memo")
        contract = memo["consultation"]
        packet = saved.opened.get("source_packet")
        report = {key: memo[key] for key in ("schema", "question", "status", "consultation")}
        if memo.get("stop_reason") in COUNCIL_STOP_TEXT:
            report["stop_reason"] = memo["stop_reason"]
        if packet and (draft := packet.get("draft")):
            from wairu.sessions.council_dialogue import dialogue_base_packet

            draft_packet = dialogue_base_packet(packet)
            report["recorded_swarm_draft"] = {key: value for key, value in draft.items() if key != "conversation_sha256"}
            if "patch_scopes" in draft:
                report["recorded_swarm_draft"]["seat_grants"] = draft_packet["seats"]
                supporting = {
                    key: {field: entry[field] for field in ("source", "revision", "first_line", "last_line", "content_sha256")}
                    for key, entry in draft_packet["entries"].items() if key not in draft["patch_scopes"]
                }
                if supporting:
                    report["recorded_swarm_draft"]["supporting_passages"] = supporting
        report["rounds"] = [{"round": number, "seal_seq": sequence, "status": seal["decision"]["status"],
                              "role_findings": bounded_findings(seal["decision"]["seats"], contract, source_packet=packet)}
                             for number, (sequence, seal) in enumerate(seals, 1)]
        report["source"] = {"id": identifier, "memo_seq": row["seq"], "memo_sha256": contract_digest(memo)}
        return {**report, "sha256": contract_digest(report)}
    if memo.get("stop_reason") == STABLE_ROUND_STOP:
        from wairu.sessions.council_review import CouncilReview

        CouncilReview(identifier, events)
    rounds = closed_round_decisions(identifier, memo, seals)
    if "blind_swarm" in memo:
        from wairu.sessions.council_blind import validate_blind_swarm

        validate_blind_swarm(memo.get("review_evidence"), memo["blind_swarm"])
    try:
        report = _project(memo, rounds, seals, shareable=shareable)
    except (KeyError, TypeError, AttributeError):
        raise ValueError("Malformed evidence in the closed council memo") from None
    if not shareable:
        report["source"] = {"id": identifier, "memo_seq": row["seq"], "memo_sha256": contract_digest(memo)}
        _attach_ballot_receipts(report["rounds"], events)
    return {**report, "sha256": contract_digest(report)}


def read_council_ballots(journal, workspace, council_id, *, round_number=None, seat=None):
    """Inspect a sealed round while its council is open or after it closes."""
    from wairu.sessions.council_round_diff import sealed_council_rounds

    try:
        identifier = UUID(council_id).hex
    except (ValueError, AttributeError):
        raise ValueError("Supply a recorded council ID") from None
    with journal.transaction() as db:
        db.execute("BEGIN")
        events = list(journal.replay_in(db, workspace, "council", identifier))
    if events and "consultation" in events[0]["body"]:
        raise ValueError("Use council memo to inspect consultation findings.")
    seals, decisions = sealed_council_rounds(identifier, events)
    if not seals:
        raise ValueError("This council has no sealed rounds.")
    number = _ballot_round_number(round_number, len(seals))
    if any(row is None for row in decisions[:number]):
        raise ValueError("An older metadata-only seal needs its closed memo before ballot inspection.")
    tail = events[-1]
    source = {"id": identifier}
    if tail["kind"] == "council.closed":
        source.update(memo_seq=tail["seq"], memo_sha256=contract_digest(tail["body"]))
    else:
        source["through_seq"] = tail["seq"]
    try:
        names = events[0]["body"].get("options", decisions[number - 1]["options"])
        options = {name: i for i, name in enumerate(names, 1)}
        rounds = _project_ballot_rounds(decisions[:number], [(s["seq"], s["body"]) for s in seals[:number]],
                                        options, shareable=False)
        _attach_ballot_receipts(rounds[-1:], events)
    except (KeyError, TypeError, AttributeError):
        raise ValueError("Malformed evidence in the sealed council round") from None
    return select_council_ballots({
        "profile": "private", "source": source, "rounds": rounds,
        "options": [{"number": i, "label": name} for name, i in options.items()],
    }, round_number=number, seat=seat)


def _attach_ballot_receipts(rounds, events):
    """Reuse the timeline's digest and attempt links for the private ballot view."""
    from wairu.sessions.trace_council_timeline import CouncilTimeline

    if not rounds:
        return
    timeline = CouncilTimeline()
    for event in events:
        if event["seq"] > rounds[-1]["seal_seq"]:
            break
        timeline.accept(event["seq"], event["kind"], event["body"])
    names = {ordinal: name for name, ordinal in timeline.roster.items()}
    for decision in rounds:
        seal = timeline.entries[decision["seal_seq"]]
        receipts = {}
        for sequence in seal.get("sealed_seat_sequences", ()):
            entry = timeline.entries[sequence]
            receipts[names[entry["ordinal"]]] = {key: entry[key] for key in (
                "kind", "sequence", "start_sequence", "attempt", "source_seal_sequence",
            ) if key in entry}
        for vote in decision["seats"]:
            if receipt := receipts.get(vote["label"]):
                vote["receipt"] = receipt


def _ballot_round_number(round_number, count):
    number = count if round_number is None else round_number
    if type(number) is not int or not 1 <= number <= count:
        raise ValueError(f"Choose a sealed round from 1 to {count}.")
    return number


def select_council_ballots(memo, *, round_number=None, seat=None):
    """Select ballots from an already verified private memo and keep their seal address."""
    if memo.get("profile") != "private" or "source" not in memo:
        raise ValueError("Ballot inspection requires a private council memo.")
    rounds = memo["rounds"]
    if not rounds:
        raise ValueError("This council has no sealed rounds.")
    number = _ballot_round_number(round_number, len(rounds))
    record = rounds[number - 1]
    seats = record["seats"]
    if seat is not None:
        match = next((row for row in seats if row["label"] == seat), None)
        if match is None:
            match = next((row for row in seats if str(row["seat"]) == str(seat)), None)
        if match is None:
            raise ValueError("Choose a named or numbered seat from that sealed round.")
        seats = [match]
    return {**record, "seats": seats, "options": memo["options"], "source": memo["source"],
            "schema": "wairu.council.ballots.v1"}


def format_council_ballots(report):
    options = {option["number"]: option["label"] for option in report["options"]}
    source = report["source"]
    reference = f"memo #{source['memo_seq']}" if "memo_seq" in source else f"journal through #{source['through_seq']}"
    lines = [
        f"Council {source['id']} · {reference}",
        f"Round {report['round']} · brief {report['brief_revision']} · seal #{report['seal_seq']}",
        f"Seal SHA-256 {report['seal_sha256']}",
        report["question"],
        "Tally · " + " · ".join(f"{options[number]} ({votes})" for number, votes in enumerate(report["votes"], 1)),
    ]
    recommendation = options.get(report["recommendation"])
    lines.append(f"Outcome · {report['status']}" + (f" · Recommendation {recommendation}" if recommendation else ""))
    if stop := COUNCIL_STOP_TEXT.get(report.get("stop_reason")):
        lines.append(stop)
    names = {vote["seat"]: vote["label"] for vote in report["seats"]}

    def seat_label(number):
        return names.get(number, f"Seat {number}")

    if quorum := report.get("quorum"):
        lines.extend(quorum_explanation(quorum, option_label=options.__getitem__, seat_label=seat_label))
    if sensitivity := report.get("recommendation_sensitivity"):
        lines.extend(sensitivity_explanation(sensitivity, seat_label=seat_label))
    for vote in report["seats"]:
        name = f"Seat {vote['seat']} · {vote['label']}"
        stance = options.get(vote["choice"], vote["status"].replace("_", " "))
        lines.extend(("", f"{name} · {stance}" + (" · dissent" if vote["dissent"] else "")))
        if prior := vote.get("carried_from_round"):
            lines.append(f"Carried from round {prior}")
        if receipt := vote.get("receipt"):
            detail = f"Receipt #{receipt['sequence']} · {receipt['kind']}"
            if start := receipt.get("start_sequence"):
                detail += f" · request #{start}"
                if attempt := receipt.get("attempt"):
                    detail += f" · attempt {attempt}"
            if seal := receipt.get("source_seal_sequence"):
                detail += f" · source seal #{seal}"
            lines.append(detail)
        if route := vote.get("resolved_route"):
            lines.append(f"Served by · {route}")
        if usage := vote.get("usage"):
            counts = (f"Saved ballot tokens · {usage.get('prompt_tokens', 'unknown')} in / "
                      f"{usage.get('completion_tokens', 'unknown')} out")
            if "reasoning_tokens" in usage:
                counts += f" · including {usage['reasoning_tokens']:,} reasoning"
            lines.append(counts)
        if failure := vote.get("provider_failure"):
            lines.append(format_provider_failure(failure))
        if message := COMPLETION_ISSUES.get(vote.get("completion_issue")):
            lines.append(message)
        if missing := vote.get("missing_rationale_citations"):
            lines.append("Missing rationale passages · " + ", ".join(missing))
        if ballot := vote.get("ballot"):
            for key, label in zip(_VOTE_TEXT, ("Rationale", "Objection", "Verification"), strict=True):
                lines.extend(("", label, ballot[key]))
        else:
            lines.append("No ballot recorded for this seat.")
        for citation in vote["citations"]:
            lines.append(f"Claim {citation['claim']} → passage {citation['passage']} · {citation['field'].replace('_', ' ')}")
    return "".join(char for char in "\n".join(lines) if char.isprintable() or char in "\n\t")


def _discussion_excerpt(value: str, size: int) -> str:
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in value).split())
    data = text.encode()
    return _md(text if len(data) <= size else data[:size - 3].decode(errors="ignore") + "…")


def format_council_discussion(memo: dict, focus: str | None = None) -> str:
    """Quote bounded decision evidence for an editable prompt in the owning harness."""
    if focus is None:
        focus = "Assess this council advice against the current workspace. Identify the next action and how to verify it."
    focus = focus.strip()
    if (not focus or focus.startswith("/") or len(focus.encode()) > 2_048
            or any(not ch.isprintable() and ch not in "\n\t" for ch in focus)):
        raise ValueError("Use a chat prompt with up to 2,048 UTF-8 bytes for --focus.")
    return focus + "\n\n" + quote_council_decision(memo)


def quote_council_decision(memo: dict) -> str:
    if memo.get("schema") == CONSULTATION_SCHEMA:
        source = memo["source"]
        lines = [f"Saved council {source['id']} · memo #{source['memo_seq']} · sha256 {source['memo_sha256']}",
                 "Question · " + _discussion_excerpt(memo["question"], 840), f"Outcome · {memo['status']}"]
        if memo["rounds"]:
            for finding in memo["rounds"][-1]["role_findings"]:
                heading = f"{finding['seat']} · {_discussion_excerpt(finding['deliverable'], 128)}"
                lines.append(f"{heading} · {_discussion_excerpt(finding['finding'], 300)}")
                lines.extend(f"  {field.capitalize()} · {_discussion_excerpt(finding[field], 180)}"
                             for field in EXPLANATIONS[1:])
        return "\n".join(lines)
    labels = {row["number"]: _discussion_excerpt(row["label"], 128) for row in memo["options"]}
    source = memo["source"]
    lines = [
        f"Saved council {source['id']} · memo #{source['memo_seq']} · sha256 {source['memo_sha256']}",
        "Question · " + _discussion_excerpt(memo["question"], 840),
        f"Outcome · {memo['status']}",
        f"Recommendation · {labels.get(memo['recommendation'], 'none recorded')}",
    ]
    if method := memo.get("method"):
        lines.append(f"Decision method · {method}")
    if not memo["rounds"]:
        lines.append("No round was sealed.")
    else:
        last = memo["rounds"][-1]
        lines.append(f"Last sealed round {last['round']} · brief {last['brief_revision']} · receipt #{last['seal_seq']}")
        votes = sorted(zip(labels, last["votes"], strict=True), key=lambda row: -row[1])
        lines.extend(f"Tally · {labels[n]} · {count}" for n, count in votes[:16])
        if len(votes) > 16:
            lines.append(f"{len(votes) - 16} more choices in the sealed memo.")
        if quorum := last.get("quorum"):
            names = {seat["seat"]: _discussion_excerpt(seat["label"], 64) for seat in last["seats"]}
            lines.extend(quorum_explanation(quorum, option_label=labels.__getitem__, seat_label=names.__getitem__))
        roster = sorted(last["seats"], key=lambda row: not row["dissent"])
        for seat in roster[:12]:
            label = _discussion_excerpt(seat["label"], 64)
            stance = labels.get(seat["choice"], seat["status"].replace("_", " "))
            kind = "Dissent" if seat["dissent"] else "Seat"
            lines.append(f"{kind} · {label} · {stance}")
            if ballot := seat.get("ballot"):
                lines.extend(f"  {title} · {_discussion_excerpt(ballot[key], 160)}" for key, title in (
                    ("rationale", "Rationale"), ("strongest_objection", "Objection"), ("verification", "Proposed check"),
                ))
        if len(roster) > 12:
            lines.append(f"{len(roster) - 12} more seats in the sealed memo.")
        seen = set()
        earlier = []
        selected = memo["recommendation"]
        for round_ in reversed(memo["rounds"][:-1]):
            for seat in round_["seats"]:
                if (ballot := seat.get("ballot")) and (selected is None or seat["choice"] != selected):
                    identity = seat["seat"], seat["choice"], ballot["strongest_objection"]
                    if identity not in seen:
                        seen.add(identity)
                        earlier.append(
                            f"Earlier objection · round {round_['round']} · {_discussion_excerpt(seat['label'], 64)}"
                            f" · {labels.get(seat['choice'], 'abstained')}"
                            f" · {_discussion_excerpt(ballot['strongest_objection'], 160)}"
                        )
        lines.extend(earlier[:6])
        if len(earlier) > 6:
            lines.append(f"{len(earlier) - 6} more earlier objections in the sealed memo.")
    return "\n".join(f"> {line}" for line in lines)


def closed_round_decisions(identifier, memo, seals):
    """Join legacy metadata-only seals to the decisions in their closed memo."""
    if memo.get("council_id") != identifier or memo.get("status") not in _OUTCOMES:
        raise ValueError("Invalid closed council memo")
    rounds = memo.get("rounds", [memo])
    if len(rounds) != len(seals) or (not rounds and memo["status"] != "ended"):
        raise ValueError("The closed council memo differs from its sealed rounds")
    for number, (decision, (_, seal)) in enumerate(zip(rounds, seals, strict=True), 1):
        if seal.get("round") != number or ("decision" in seal and seal["decision"] != decision):
            raise ValueError("The closed council memo differs from its sealed rounds")
    if memo["status"] != "ended" and any(
        memo.get(key) != rounds[-1].get(key)
        for key in ("question", "options", "seats", "status", "recommendation", "stop_reason", "round_stability")
    ):
        raise ValueError("The council recommendation differs from its final seal")
    return rounds


def _project_ballot_rounds(rounds, seals, options, *, shareable):
    seats, passages, claims = {}, {}, {}
    history = []
    for number, (decision, (at, seal)) in enumerate(zip(rounds, seals, strict=True), 1):
        if decision["options"] != list(options):
            raise ValueError("A sealed council round changed its decision options")
        revision = decision.get("brief_revision", 1)
        votes = [decision["votes"].get(option, 0) for option in options]
        if (decision["status"] not in ("advisory", "unresolved") or type(revision) is not int or revision < 1
                or any(type(value) is not int or value < 0 for value in votes)):
            raise ValueError("Invalid tally in a sealed council round")
        recommendation = _choice(options, decision["recommendation"])
        roster = [
            _voter(row, options, seats, passages, claims, recommendation, shareable=shareable)
            for row in decision["seats"]
        ]
        observed = [0] * len(options)
        for vote in roster:
            if vote["status"] == "voted":
                if vote["choice"] is None:
                    raise ValueError("A recorded vote has no decision option")
                observed[vote["choice"] - 1] += 1
        if observed != votes or len({vote["seat"] for vote in roster}) != len(roster):
            raise ValueError("The sealed tally differs from its recorded ballots")
        summary = {
            "round": number, "brief_revision": revision,
            "status": decision["status"], "recommendation": recommendation,
            "votes": votes,
            "seats": roster,
        }
        if decision.get("stop_reason") in COUNCIL_STOP_TEXT:
            summary["stop_reason"] = decision["stop_reason"]
        if quorum := sealed_quorum_evidence(decision, option_ids=options, seat_ids=seats):
            summary["quorum"] = quorum
        if not shareable:
            summary.update(question=decision["question"], seal_seq=at, seal_sha256=contract_digest(seal))
            if sensitivity := sealed_recommendation_sensitivity(decision, seat_ids=seats):
                summary["recommendation_sensitivity"] = sensitivity
            facilitator = decision.get("facilitation") or {}
            if rejection := recorded_context_rejection(facilitator):
                summary["facilitator_context_rejection"] = rejection
            if refit := recorded_context_refit(facilitator):
                summary["facilitator_context_refit"] = refit
            if failure := _provider_failure(facilitator):
                summary["facilitator_failure"] = failure
            if (issue := facilitator.get("completion_issue")) in COMPLETION_ISSUES:
                summary["facilitator_completion_issue"] = issue
        history.append(summary)
    return history


def _project(memo, rounds, seals, *, shareable):
    options = {name: number for number, name in enumerate(memo["options"], 1)}
    report = {
        "schema": _SCHEMA, "profile": "shareable" if shareable else "private",
        "status": memo["status"], "recommendation": _choice(options, memo["recommendation"]),
        "options": [{"number": number, **({} if shareable else {"label": option})}
                    for option, number in options.items()],
        "rounds": _project_ballot_rounds(rounds, seals, options, shareable=shareable),
    }
    if memo.get("decision_method") in METHODS:
        report["method"] = memo["decision_method"]
    if memo.get("stop_reason") in COUNCIL_STOP_TEXT:
        report["stop_reason"] = memo["stop_reason"]
    if proof := memo.get("round_stability"):
        report["round_stability"] = {"round_count": proof["round_count"]} if shareable else proof
    if memo.get("citation_policy") in (RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY):
        report["citation_policy"] = memo["citation_policy"]
    if interrupted := memo.get("interrupted_round"):
        number = interrupted.get("round")
        if type(number) is not int or number != len(rounds) + 1:
            raise ValueError("Invalid interrupted round in the closed council memo")
        report["interrupted_round"] = {"round": number, "unconfirmed": len(interrupted.get("unconfirmed", ()))}
    if not shareable:
        report["question"] = memo["question"]
        if isinstance(evidence := memo.get("review_evidence"), dict):
            from wairu.sessions.council_ballot_audit import SCHEMA as BALLOT_AUDIT_SCHEMA
            from wairu.sessions.council_spec_draft import SPEC_DRAFT_EVIDENCE, draft_metadata
            from wairu.sessions.council_swarm_draft import SWARM_DRAFT_EVIDENCE, verified_draft_metadata
            from wairu.sessions.council_swarm_edit import SWARM_EDIT_EVIDENCE, edit_metadata

            if evidence.get("schema") == SWARM_EDIT_EVIDENCE:
                report["recorded_edit"] = {"batch_id": evidence["batch_id"], **edit_metadata(evidence["edit"])}
            elif evidence.get("schema") == SPEC_DRAFT_EVIDENCE:
                report["recorded_spec_draft"] = {"batch_id": evidence["batch_id"], **draft_metadata(evidence["draft"])}
            elif evidence.get("schema") == SWARM_DRAFT_EVIDENCE:
                report["recorded_swarm_draft"] = {"batch_id": evidence["batch_id"], **verified_draft_metadata(evidence["draft"])}
            elif evidence.get("schema") == BALLOT_AUDIT_SCHEMA:
                origin = evidence["origin"]
                report["ballot_audit_origin"] = {key: origin[key] for key in (
                    "council_id", "round", "seal_sequence", "seal_sha256", "ballot_sha256", "source_packet_sha256",
                )}
        if rounds and "blind_swarm" in memo:
            report["blind_swarm"] = memo["blind_swarm"]
            report["blind_findings"] = memo["review_evidence"]["findings"]
        if spend := memo.get("spend"):
            report["local_spend"] = {key: spend[key] for key in ("settled", "held", "unconfirmed_hold")}
            if spend.get("usage_samples"):
                report["known_usage"] = {key: spend[key] for key in ("input_tokens", "output_tokens", "usage_samples")}
        elif observed := _round_usage(rounds):
            report["known_usage"] = observed
    return report


def _choice(options, value):
    if value is None:
        return None
    if value not in options:
        raise ValueError("A sealed vote names an option outside its brief")
    return options[value]


def _voter(row, options, seats, passages, claims, recommendation, *, shareable):
    name = row["seat"]
    number = seats.setdefault(name, len(seats) + 1)
    ballot = row.get("ballot")
    choice = _choice(options, ballot["choice"]) if ballot else None
    state = row["status"]
    vote = {
        "seat": number, "status": state if state in _SEAT_STATES else "other",
        "choice": choice,
        "dissent": state == "voted" and recommendation is not None and choice != recommendation,
        "citations": [_citation(c, number, passages, claims, shareable=shareable)
                      for c in row.get("source_citations", ())],
    }
    if carried := row.get("carried_from"):
        if type(carried.get("round")) is not int or carried["round"] < 1:
            raise ValueError("Invalid carried ballot in a sealed council round")
        vote["carried_from_round"] = carried["round"]
    if not shareable:
        vote["label"] = name
        if rejection := recorded_context_rejection(row):
            vote["context_rejection"] = rejection
        if refit := recorded_context_refit(row):
            vote["context_refit"] = refit
        if tokenizer := recorded_tokenizer_preflight(row):
            vote["tokenizer_preflight"] = tokenizer
        if failure := _provider_failure(row):
            vote["provider_failure"] = failure
        if (issue := row.get("completion_issue")) in COMPLETION_ISSUES:
            vote["completion_issue"] = issue
        if missing := missing_rationale_citation_ids(row):
            vote["missing_rationale_citations"] = missing
        if rejection := recorded_citation_rejection(row):
            vote["citation_rejection"] = rejection
        if corrections := recorded_citation_offset_corrections(row):
            vote["citation_offset_corrections"] = corrections
        if corrections := recorded_citation_entry_corrections(row):
            vote["citation_entry_corrections"] = corrections
        ordinals = row.get("duplicate_citation_ordinals")
        if isinstance(ordinals, list) and ordinals and all(type(item) is int and 2 <= item <= 12 for item in ordinals):
            vote["duplicate_citation_ordinals"] = ordinals
        if (finish := row.get("finish_reason")) in ("stop", "length"):
            vote["finish_reason"] = finish
        if route := row.get("resolved"):
            vote["resolved_route"] = route
        if VLLM_IDENTITY in row:
            vote[VLLM_IDENTITY] = row[VLLM_IDENTITY]
            if reported := row.get("reported_model"):
                vote["reported_model"] = reported
        if ballot:
            vote["ballot"] = {key: ballot[key] for key in _VOTE_TEXT}
        if usage := row.get("usage"):
            vote["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens") if key in usage}
            details = TokenDetails.observed(usage)
            if "reasoning_tokens" in details.tokens:
                vote["usage"]["reasoning_tokens"] = details.tokens["reasoning_tokens"]
    return vote


def _provider_failure(record):
    diagnostics = record.get("provider_diagnostics")
    failure = diagnostics.get("failure") if isinstance(diagnostics, dict) else None
    return failure if valid_provider_failure(failure) else None


def _round_usage(rounds):
    samples = []
    for decision in rounds:
        participants = [*decision["seats"], decision.get("facilitation") or {}]
        for row in participants:
            if row.get("carried_from") or not (usage := row.get("usage")):
                continue
            pair = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if all(type(value) is int and value >= 0 for value in pair):
                samples.append(pair)
    if samples:
        return {"input_tokens": sum(row[0] for row in samples), "output_tokens": sum(row[1] for row in samples),
                "usage_samples": len(samples)}
    return None


def _citation(citation, seat, passages, claims, *, shareable):
    field, entry = citation["field"], citation["entry_id"]
    if field not in _CITATION_FIELDS:
        raise ValueError("Invalid field in sealed council citation")
    start, end, digest = (citation[key] for key in ("start", "end", "quote_sha256"))
    claim = claims.setdefault((seat, field, entry, start, end, digest), len(claims) + 1)
    passage = passages.setdefault(entry, len(passages) + 1)
    return {
        "claim": claim, "field": field, "passage": passage,
        **({} if shareable else {"entry_id": entry, "start": start, "end": end, "quote_sha256": digest}),
    }


def _md(value: str) -> str:
    plain = " ".join("".join(ch if ch.isprintable() else " " for ch in value).split())
    return re.sub(r"([\\`*_{}\[\]()#!|~])", r"\\\1", html.escape(plain, quote=False))


def format_council_memo(report: dict) -> str:
    if report.get("schema") == CONSULTATION_SCHEMA:
        source = report["source"]
        lines = ["# Private Council consultation", "", f"**Outcome** {report['status']}",
                 f"**Council** `{source['id']}` · memo #{source['memo_seq']}", "", _md(report["question"])]
        if stop := COUNCIL_STOP_TEXT.get(report.get("stop_reason")):
            lines.append(stop)
        draft = report.get("recorded_swarm_draft")
        if draft:
            lines.extend(("", "## Verified Swarm draft", "",
                          f"Batch `{draft['batch']}` · member {draft['member']} · generation {draft['generation']} · "
                          f"result #{draft['receipt']}",
                          f"Draft `{draft['head']}` · {_md(draft['verification']['check'])} passed"))
            if repair := draft.get("repair_base"):
                failure = repair["failure"]
                lines.append(f"Repair starts at `{failure['draft_commit']}` · {_md(failure['check'])} failed "
                             f"(exit {repair['exit_code']})")
            if scopes := draft.get("patch_scopes"):
                for seat, entries in draft["seat_grants"].items():
                    for entry in entries:
                        if entry not in scopes:
                            passage = draft["supporting_passages"][entry]
                            lines.extend(("", f"**{_md(seat)}** · `{_md(passage['source'])}` · "
                                          f"lines {passage['first_line']}-{passage['last_line']}"))
                            continue
                        scope = scopes[entry]
                        lines.extend(("", f"**{_md(seat)}** · patch `{scope['patch_sha256']}`"))
                        if paths := scope["paths"]:
                            lines.extend(f"- Included `{_md(path)}`" for path in paths["selected"])
                            if omitted := paths["omitted"]:
                                lines.append(f"- {len(omitted)} changed files omitted")
        for row in report["rounds"]:
            lines.extend(("", f"## Round {row['round']} · {row['status']}"))
            for finding in row["role_findings"]:
                lines.extend(("", f"### {_md(finding['seat'])} · {_md(finding['deliverable'])}"))
                lines.extend(f"- **{field.capitalize()}** {_md(finding[field])}" for field in EXPLANATIONS)
                if finding["brief_quote"]:
                    lines.append(f"- **From the brief** {_md(finding['brief_quote'])}")
                if citation := finding.get("source_citation"):
                    if citation.get("origin") == "research":
                        lines.append(f"- **Archived web passage** Snapshot `{citation['snapshot_id']}` · "
                                     f"extraction `{citation['extraction_id']}` · excerpt line {citation['line']} · "
                                     f"passage UTF-8 bytes {citation['start']}–{citation['end']} (end excluded)")
                    else:
                        path = _md(citation["path"])
                        source = f"{path}:{citation['file_line']}" if "file_line" in citation else path
                        kind = "Committed source" if "commit" in citation else "Workspace source"
                        if draft:
                            source = f"{path}:{citation['line']}"
                            kind = "Verified patch"
                        revision = citation.get("commit") or citation["revision"]
                        lines.append(f"- **{kind}** {source} at `{revision}` · "
                                     f"UTF-8 bytes {citation['start']}–{citation['end']} (end excluded)")
        return "\n".join(lines) + "\n"
    options = {row["number"]: _md(row.get("label", f"Option {row['number']}")) for row in report["options"]}
    lines = ["# Council decision memo", "", f"**Outcome** {report['status']}"]
    if stop := COUNCIL_STOP_TEXT.get(report.get("stop_reason")):
        lines.append(stop)
    if recommendation := report["recommendation"]:
        lines.append(f"**Recommendation** {options[recommendation]}")
    if method := report.get("method"):
        lines.append(f"**Method** {method}")
    if report.get("citation_policy") == RATIONALE_CITATION_POLICY:
        lines.append("**Voting rule** Each counted vote has a verified rationale citation")
    elif report.get("citation_policy") == REQUIRED_RATIONALE_POLICY:
        lines.append("**Voting rule** Each counted vote has a verified rationale citation for every required passage")
    if source := report.get("source"):
        lines.extend((f"**Council** `{source['id']}` · memo #{source['memo_seq']}",
                      "", "## Decision question", "", _md(report["question"])))
    lines.extend(("", "## Options", "", *(f"{n}. {label}" for n, label in options.items())))
    if origin := report.get("ballot_audit_origin"):
        lines.extend(("", "## Audited ballot", "",
                      f"Council `{_md(origin['council_id'])}` · round {origin['round']} · seal #{origin['seal_sequence']}",
                      f"Ballot `{_md(origin['ballot_sha256'])}`"))
    if edit := report.get("recorded_edit"):
        lines.extend(("", "## Recorded worker edit", "",
                      f"Worker {edit['member']} · generation {edit['generation']} · result #{edit['receipt']} · "
                      f"operation {edit['operation']} · {_md(edit['state'])}",
                      f"`wairu swarm diff {edit['batch_id']} {edit['member']} --generation {edit['generation']} "
                      f"--receipt {edit['receipt']} --operation {edit['operation']}`"))
    if draft := report.get("recorded_spec_draft"):
        lines.extend(("", "## Verified specification draft", "",
                      f"Task `{_md(draft['task_id'])}` · worker {draft['member']} · "
                      f"generation {draft['generation']} · result #{draft['receipt']}",
                      f"Draft `{draft['head']}` · check `{_md(draft['verification']['check'])}` passed"))
    if draft := report.get("recorded_swarm_draft"):
        lines.extend(("", "## Verified Swarm draft", "",
                      f"Worker {draft['member']} · generation {draft['generation']} · result #{draft['receipt']}",
                      f"Draft `{draft['head']}` · check `{_md(draft['verification']['check'])}` passed"))
        if repair := draft.get("repair_base"):
            failure = repair["failure"]
            lines.extend((
                f"Repair-only review from `{failure['draft_commit']}` · check `{_md(failure['check'])}` failed "
                f"(exit {repair['exit_code']})",
                f"Failed check `{failure['run']}` · patch SHA-256 `{draft['diff_sha256']}`",
            ))
        if scope := draft.get("path_scope"):
            lines.extend(("", "File-scoped review", ""))
            lines.extend(f"- Included `{_md(path)}`" for path in scope["selected"])
            lines.extend(f"- Omitted `{_md(path)}`" for path in scope["omitted"])
            if not draft.get("repair_base"):
                lines.extend(("", f"Patch SHA-256 `{draft['diff_sha256']}`"))
    if attribution := report.get("blind_swarm"):
        lines.extend(("", "## Blind swarm attribution", ""))
        findings = {row["id"]: row["summary"] for row in report["blind_findings"]}
        for row in attribution["members"]:
            identifier = row["finding_id"]
            finding = f"- `{identifier}` · worker {_md(row['id'])} · generation {row['generation']}"
            if sequence := row.get("result_sequence"):
                finding += f" · result #{sequence}"
            lines.append(finding)
            lines.append(f"  - {_md(findings[identifier])}")
    for decision in report["rounds"]:
        lines.extend(("", f"## Round {decision['round']} · brief {decision['brief_revision']}", ""))
        if "seal_seq" in decision:
            lines.extend((f"Seal #{decision['seal_seq']}", ""))
            if decision["question"] != report["question"]:
                lines.extend((_md(decision["question"]), ""))
        tally = ", ".join(f"{options[n]} ({count})" for n, count in enumerate(decision["votes"], 1))
        lines.extend((f"**Outcome** {decision['status']} · **Tally** {tally}", ""))
        if decision["recommendation"]:
            lines.extend((f"**Round recommendation** {options[decision['recommendation']]}", ""))
        if quorum := decision.get("quorum"):
            names = {vote["seat"]: _md(vote.get("label", f"Seat {vote['seat']}")) for vote in decision["seats"]}
            lines.extend(quorum_explanation(quorum, option_label=options.__getitem__, seat_label=names.__getitem__))
            lines.append("")
        if sensitivity := decision.get("recommendation_sensitivity"):
            names = {vote["seat"]: _md(vote["label"]) for vote in decision["seats"]}
            lines.extend(f"- {line}" for line in sensitivity_explanation(sensitivity, seat_label=names.__getitem__))
            lines.append("")
        if failure := decision.get("facilitator_failure"):
            lines.extend((f"**Facilitator** {format_provider_failure(failure)}", ""))
        lines.extend(f"**Facilitator** {line}"
                     for line in context_rejection_lines(decision.get("facilitator_context_rejection")))
        if refit := decision.get("facilitator_context_refit"):
            lines.append(f"**Facilitator** {context_refit_line(refit)}")
        if message := COMPLETION_ISSUES.get(decision.get("facilitator_completion_issue")):
            lines.extend((f"**Facilitator** {message}", ""))
        for vote in decision["seats"]:
            name = f"Seat {vote['seat']}"
            if "label" in vote:
                name += f" ({_md(vote['label'])})"
            stance = options[vote["choice"]] if vote["choice"] is not None else vote["status"].replace("_", " ")
            label = f"- **{name}** · {stance}"
            if vote["dissent"]:
                label += " · dissent"
            if prior := vote.get("carried_from_round"):
                label += f" · carried from round {prior}"
            lines.append(label)
            if route := vote.get("resolved_route"):
                lines.append(f"  - **Served by** {_md(route)}")
            if VLLM_IDENTITY in vote:
                identity = vote[VLLM_IDENTITY]
                basis = f"vLLM catalog `{identity[:12]}`" if identity else "vLLM catalog identity unavailable"
                if reported := vote.get("reported_model"):
                    basis += f" · response {_md(reported)}"
                lines.append(f"  - **Model identity** {basis}")
            if failure := vote.get("provider_failure"):
                lines.append(f"  - {format_provider_failure(failure)}")
            lines.extend(f"  - {line}" for line in context_rejection_lines(vote.get("context_rejection")))
            if refit := vote.get("context_refit"):
                lines.append(f"  - {context_refit_line(refit)}")
            if tokenizer := TOKENIZER_PREFLIGHT_ISSUES.get(vote.get("tokenizer_preflight")):
                lines.append(f"  - {tokenizer}")
            if message := COMPLETION_ISSUES.get(vote.get("completion_issue")):
                lines.append(f"  - {message}")
            if missing := vote.get("missing_rationale_citations"):
                lines.append("  - Missing rationale passages · " + ", ".join(missing))
            if message := format_citation_rejection(vote):
                lines.append(f"  - {message}")
            lines.extend(f"  - {message}" for message in format_citation_offset_corrections(vote))
            lines.extend(f"  - {message}" for message in format_citation_entry_corrections(vote))
            if ordinals := vote.get("duplicate_citation_ordinals"):
                lines.append("  - Repeated verified citations combined at entries " + ", ".join(map(str, ordinals)))
            if ballot := vote.get("ballot"):
                lines.extend(f"  - **{title}** {_md(ballot[key])}" for key, title in
                             zip(_VOTE_TEXT, ("Rationale", "Objection", "Verification"), strict=True))
            if vote["citations"]:
                lines.append("  - **Citations** " + ", ".join(
                    f"claim {c['claim']} → passage {c['passage']} ({c['field'].replace('_', ' ')})"
                    for c in vote["citations"]
                ))
    if spend := report.get("local_spend"):
        lines.extend(("", f"**Local spend** {format_usd(spend['settled'])} settled · "
                      f"{format_usd(spend['held'])} held ({format_usd(spend['unconfirmed_hold'])} unconfirmed)"))
    if usage := report.get("known_usage"):
        lines.extend(("", f"**Observed tokens** {usage['input_tokens']:,} in / {usage['output_tokens']:,} out "
                      f"across {usage['usage_samples']} replies"))
    if interrupted := report.get("interrupted_round"):
        lines.extend(("", f"Round {interrupted['round']} ended before seal · "
                      f"{interrupted['unconfirmed']} unconfirmed requests"))
    if source and report["status"] in {"advisory", "unresolved"}:
        lines.extend(("", f"**Plan preview** `/council plan {source['id']}`"))
    lines.extend(("", f"**Report SHA-256** `{report['sha256']}`"))
    return "\n".join(lines)
