"""Fixed advisory decision methods over the council's recorded rounds."""

from __future__ import annotations

from collections import Counter

from wairu.config import load_default_config
from wairu.sessions.council_catalog import VLLM_IDENTITY, VLLM_IDENTITY_POLICY
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.provider_failure import valid_provider_failure

MAX_COUNCIL_ROUNDS = load_default_config()["wairu"]["council"]["max_rounds"]
# Saved quorums without these fields use the original voting rule.
_LEGACY_DIVERSITY_MINIMUM = 2
DIVERSITY_MINIMA = ("minimum_serving_routes", "minimum_model_identities")


def council_round_ceiling(settings: dict | None = None) -> int:
    ceiling = (settings or {}).get("max_rounds", MAX_COUNCIL_ROUNDS)
    if type(ceiling) is not int or not 1 <= ceiling <= MAX_COUNCIL_ROUNDS:
        raise ValueError(f"[wairu.council] max_rounds must be between 1 and {MAX_COUNCIL_ROUNDS}")
    return ceiling


def validate_council_rounds(rounds: int, settings: dict | None = None) -> None:
    ceiling = council_round_ceiling(settings)
    if type(rounds) is not int or not 1 <= rounds <= ceiling:
        raise ValueError(f"This profile allows up to {ceiling} council rounds")


def configured_quorum_diversity(settings: dict) -> dict[str, int]:
    result = {}
    for key in DIVERSITY_MINIMA:
        value = settings.get(key, _LEGACY_DIVERSITY_MINIMUM)
        if type(value) is not int or value < 1:
            raise ValueError(f"[wairu.council] {key} must be a positive integer")
        if value != _LEGACY_DIVERSITY_MINIMUM:
            result[key] = value
    return result


def quorum_diversity(quorum: dict | None) -> tuple[int, int]:
    quorum = quorum or {}
    routes, models = DIVERSITY_MINIMA
    return quorum.get(routes, _LEGACY_DIVERSITY_MINIMUM), quorum.get(models, _LEGACY_DIVERSITY_MINIMUM)


def council_quorum(policy: dict, seats: list[str]) -> dict:
    """Validate a preset's quorum and freeze required seats in roster order."""
    fields = {"minimum_votes", "required_seats", *DIVERSITY_MINIMA}
    if not isinstance(policy, dict) or not policy or policy.keys() - fields:
        raise ValueError("Council quorum accepts " + ", ".join(sorted(fields)))
    majority = len(seats) // 2 + 1
    minimum = policy.get("minimum_votes", majority)
    if type(minimum) is not int or not majority <= minimum <= len(seats):
        raise ValueError(f"Council quorum minimum_votes must be an integer from {majority} to {len(seats)}")
    required = policy.get("required_seats", [])
    if not isinstance(required, list) or any(not isinstance(seat, str) or seat not in seats for seat in required):
        raise ValueError("Council quorum required_seats must name voting seats in the roster")
    if len(set(required)) != len(required):
        raise ValueError("Council quorum required_seats must be unique")
    diversity = {key: policy[key] for key in DIVERSITY_MINIMA if key in policy}
    for key, value in diversity.items():
        if type(value) is not int or not 1 <= value <= len(seats):
            raise ValueError(f"Council quorum {key} must be an integer from 1 to {len(seats)}")
    return {"minimum_votes": minimum, "required_seats": [seat for seat in seats if seat in required], **diversity}


def format_quorum(quorum: dict) -> str:
    required = ", ".join(quorum["required_seats"])
    label = f"Quorum · {quorum['minimum_votes']} votes" + (f" · required {required}" if required else "")
    if any(key in quorum for key in DIVERSITY_MINIMA):
        routes, models = quorum_diversity(quorum)
        label += f" · {routes} serving {'route' if routes == 1 else 'routes'}"
        label += f" · {models} model {'identity' if models == 1 else 'identities'}"
    return label


def sealed_quorum_evidence(decision, *, option_ids=None, seat_ids=None):
    """Explain the ordinary voting gate using the sealed ballots and serving counts."""
    policy = decision.get("quorum")
    if decision.get("decision_stage") or (policy is None and decision["recommendation"] is not None):
        return None
    records = decision["seats"]
    rules = council_quorum(policy, [row["seat"] for row in records]) if policy is not None else {
        "minimum_votes": len(records) // 2 + 1, "required_seats": [],
    }
    minimum, required = rules["minimum_votes"], rules["required_seats"]
    min_routes, min_models = quorum_diversity(rules)
    choice_id = option_ids.__getitem__ if option_ids is not None else str
    seat_id = seat_ids.__getitem__ if seat_ids is not None else str
    support = decision.get("support", {})
    choices = []
    for option in decision["options"]:
        votes = decision["votes"].get(option, 0)
        agreeing = {row["seat"] for row in records if row["status"] == "voted" and row["ballot"]["choice"] == option}
        if type(votes) is not int or votes != len(agreeing):
            raise ValueError("Sealed quorum differs from the recorded ballots")
        evidence = support.get(option, {})
        counts = {key: evidence[key] for key in ("distinct_routes", "distinct_model_identities") if key in evidence}
        if any(type(value) is not int or not 0 <= value <= votes for value in counts.values()):
            raise ValueError("Invalid serving counts in the sealed quorum")
        choices.append({
            "option": choice_id(option), "votes": votes, "votes_short": max(0, minimum - votes),
            "missing_required_seats": [seat_id(name) for name in required if name not in agreeing],
            "diversity_shortfall": votes >= minimum and (
                counts.get("distinct_routes", min_routes) < min_routes
                or counts.get("distinct_model_identities", min_models) < min_models
            ),
            **counts,
        })
    return {"minimum_votes": minimum, "required_seats": [seat_id(name) for name in required], "choices": choices,
            **{key: rules[key] for key in DIVERSITY_MINIMA if key in rules}}


def quorum_explanation(quorum, *, option_label=str, seat_label=str):
    """Format only the binding quorum conditions for supported choices."""
    lines = [format_quorum({**quorum, "required_seats": [seat_label(seat) for seat in quorum["required_seats"]]})]
    min_routes, min_models = quorum_diversity(quorum)
    for choice in quorum["choices"]:
        if not choice["votes"]:
            continue
        reasons = []
        if short := choice["votes_short"]:
            reasons.append(f"{short} more {'vote' if short == 1 else 'votes'} needed")
        if missing := choice["missing_required_seats"]:
            reasons.append("missing support from " + ", ".join(seat_label(seat) for seat in missing))
        if choice["diversity_shortfall"]:
            if choice.get("distinct_model_identities", min_models) < min_models:
                count = choice["distinct_model_identities"]
                reasons.append(f"{count} distinct model {'identity' if count == 1 else 'identities'} · need {min_models}")
            else:
                reasons.append(f"fewer than {min_routes} distinct serving routes")
        if reasons:
            lines.append(" · ".join([option_label(choice["option"]), *reasons]))
    return lines


METHODS = {
    "single": ("assessment",),
    "self-critique": ("initial_assessment", "self_critique"),
    "paired": ("independent_drafts", "synthesis"),
    "facilitated": ("blind_vote", "facilitated_vote"),
}


def method_rounds(method: str, seat_count: int, facilitator: bool) -> int:
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("Choose --method single, self-critique, paired or facilitated")
    minimum, maximum = (2, 16) if method == "facilitated" else (2, 2) if method == "paired" else (1, 1)
    if not minimum <= seat_count <= maximum:
        limit = str(minimum) if minimum == maximum else f"{minimum} to {maximum}"
        raise ValueError(f"The {method} method requires {limit} voting seats")
    if method == "facilitated" and not facilitator:
        raise ValueError("The facilitated method requires a separate --facilitator route")
    if facilitator and method != "facilitated":
        raise ValueError(f"The {method} method uses only the selected voting routes")
    return len(METHODS[method])


def active_seats(method: str | None, number: int, seats):
    return seats[:1] if method == "paired" and number == 2 else seats


def method_calls(method: str | None, seat_index: int, rounds: int) -> int:
    return 1 if method == "paired" and seat_index == 1 else rounds


def model_identity(record: dict) -> tuple[str, str] | None:
    adapter, _, model = record["resolved"].partition(":")
    proof = record.get("openrouter_spend")
    if not proof and (phases := record.get("engine_phases")) and phases[-1]["phase"] == "council.ballot":
        proof = phases[-1].get("managed_charge", {}).get("openrouter_spend")
    if proof:
        return "openrouter", proof.get("billed_model") or record.get("reported_model") or model
    if VLLM_IDENTITY in record:
        proof = record[VLLM_IDENTITY]
        return (VLLM_IDENTITY_POLICY, proof) if proof else None
    return adapter, record.get("reported_model") or model


def voting_support(agreeing: list[dict], minimum: int, required: list[str], *, quorum: dict | None = None) -> dict:
    """Evaluate the ordinary voting rules with a fixed roster quorum."""
    seats = {row["seat"] for row in agreeing}
    routes = len({row["resolved"] for row in agreeing})
    models = len({identity for row in agreeing if (identity := model_identity(row)) is not None})
    missing = [seat for seat in required if seat not in seats]
    min_routes, min_models = quorum_diversity(quorum)
    checks = {
        "minimum_votes": len(agreeing) >= minimum,
        "required_seats": not missing,
        "serving_routes": routes >= min_routes,
        "model_diversity": models >= min_models,
    }
    return {
        "votes": len(agreeing), "distinct_routes": routes, "distinct_model_identities": models,
        "missing_required_seats": missing, "failed_checks": [name for name, passed in checks.items() if not passed],
    }


def sealed_recommendation_sensitivity(decision: dict, *, seat_ids: dict) -> dict | None:
    """Recheck an ordinary recommendation after omitting some sealed support."""
    choice = decision["recommendation"]
    if choice is None or decision.get("decision_stage") or decision["status"] != "advisory":
        return None
    records = decision["seats"]
    agreeing = [row for row in records if row["status"] == "voted" and row["ballot"]["choice"] == choice]
    for row in agreeing:
        resolved = row.get("resolved")
        adapter, _, model = resolved.partition(":") if isinstance(resolved, str) else ("", "", "")
        if not adapter or not model:
            return {"status": "unavailable"}
    policy = decision.get("quorum", {})
    minimum = policy.get("minimum_votes", len(records) // 2 + 1)
    required = policy.get("required_seats", [])
    baseline = voting_support(agreeing, minimum, required, quorum=policy)
    sealed = decision.get("support", {}).get(choice, {})
    counts = ("distinct_routes", "distinct_model_identities")
    if baseline["failed_checks"] or any(sealed.get(key) != baseline[key] for key in counts):
        return {"status": "unavailable"}

    by_model: dict[tuple[str, str], list[str]] = {}
    for row in agreeing:
        if (identity := model_identity(row)) is not None:
            by_model.setdefault(identity, []).append(row["seat"])

    def omit(seats: list[str]) -> dict:
        support = voting_support([row for row in agreeing if row["seat"] not in seats], minimum, required, quorum=policy)
        support["missing_required_seats"] = [seat_ids[seat] for seat in support["missing_required_seats"]]
        return {"omitted_seats": [seat_ids[seat] for seat in seats], **support}

    count = len(agreeing)
    # To drop below a diversity floor, retain its largest permitted groups.
    min_routes, min_models = quorum_diversity(policy)
    route_sizes = Counter(row["resolved"] for row in agreeing)
    model_sizes = sorted(map(len, by_model.values()), reverse=True)
    retained_routes = sum(size for _, size in route_sizes.most_common(min_routes - 1))
    retained_models = sum(model_sizes[:min_models - 1])
    smallest_loss = min(count - minimum + 1, count - retained_routes, sum(model_sizes) - retained_models)
    return {
        "status": "available", "minimum_votes": minimum,
        **{key: policy[key] for key in DIVERSITY_MINIMA if key in policy},
        "minimum_omitted_seats": 1 if required else smallest_loss,
        "seat_omissions": [omit([row["seat"]]) for row in agreeing],
        "model_omissions": [omit(seats) for seats in by_model.values()],
    }


def sensitivity_explanation(report: dict, *, seat_label=str) -> list[str]:
    """Describe the omissions that would invalidate the sealed recommendation."""
    if report["status"] == "unavailable":
        return ["Recommendation sensitivity unavailable for this seal."]
    minimum = report["minimum_votes"]
    min_routes, min_models = quorum_diversity(report)
    loss = report["minimum_omitted_seats"]
    seats = "seat" if loss == 1 else "seats"
    lines = [f"Recommendation sensitivity · At least {loss} supporting {seats} would have to be absent "
             f"with the recorded quorum fixed at {minimum} votes."]
    for group, omissions in (("seat", report["seat_omissions"]), ("model", report["model_omissions"])):
        blocked = [row for row in omissions if row["failed_checks"]]
        if not blocked:
            lines.append(f"Every single {group} omission preserves the recommendation.")
        for row in blocked:
            if group == "model" and len(row["omitted_seats"]) == 1:
                continue  # Already explained by the identical seat omission.
            names = ", ".join(seat_label(seat) for seat in row["omitted_seats"])
            failed = row["failed_checks"]
            reasons = []
            if "minimum_votes" in failed:
                reasons.append(f"{row['votes']} votes · need {minimum}")
            if "required_seats" in failed:
                reasons.append("missing required support from " + ", ".join(map(seat_label, row["missing_required_seats"])))
            if "serving_routes" in failed:
                reasons.append(f"fewer than {min_routes} serving routes")
            if "model_diversity" in failed:
                reasons.append(f"fewer than {min_models} model identities")
            subject = f"Without {names}" if group == "seat" else f"Without the model serving {names}"
            lines.append(" · ".join([subject, *reasons]))
    return lines


def validate_method_inputs(method, packet, seats, facilitator) -> None:
    if any(seat.pool_name for seat in seats) or (facilitator and facilitator.pool_name):
        raise ValueError("Decision methods use exact model routes. Choose a direct route for each participant.")
    if method == "paired" and packet:
        primary, secondary = seats
        if packet["seats"][primary.name] != packet["seats"][secondary.name]:
            raise ValueError("Give both paired reviewers the same source grants in the same order")


def decision_stage(method: str, number: int) -> dict:
    return {"method": method, "phase": METHODS[method][number - 1]}


def method_failure(method: str, number: int, records: list[dict], agenda: dict | None) -> str | None:
    if method == "facilitated" and number == 2 and (not agenda or agenda["status"] != "published"):
        return "facilitation_unavailable"
    valid = [row for row in records if row["status"] in ("voted", "abstained")]
    if not valid or len(valid) != len(records):
        return "required_assessment_missing"
    if method == "paired" and number == 1 and len({model_identity(row) for row in valid} - {None}) != 2:
        return "paired_models_not_distinct"
    return None


def record_method_outcome(decision: dict, method: str, number: int, agenda: dict | None) -> None:
    records = decision["seats"]
    final = number == len(METHODS[method])
    stage = {**decision_stage(method, number), "state": "complete" if final else "continuing"}
    if failure := method_failure(method, number, records, agenda):
        stage.update(state="incomplete", reason=failure)
        decision.update(recommendation=None, status="unresolved")
    elif len(records) == 1:
        choice = records[0]["ballot"]["choice"]
        decision.update(recommendation=choice, status="advisory" if choice is not None else "unresolved")
    decision["decision_stage"] = stage


TRANSPORT_FAILURE_STOP = "all_seat_connections_failed"
READ_TRANSPORT_TIMEOUT = {"kind": "transport_timeout", "timeout_scope": "read"}
TRANSPORT_FAILURE_STOP_TEXT = "The round ended with a connection failure for every seat. Automatic rounds stopped."
STABLE_ROUND_STOP = "stable_round_evidence"
COUNCIL_STOP_TEXT = {
    TRANSPORT_FAILURE_STOP: TRANSPORT_FAILURE_STOP_TEXT,
    STABLE_ROUND_STOP: "Automatic rounds stopped after the configured number of matching sealed rounds.",
    RANKED_SEARCH_REVOKED: "The ranked search grant was revoked before a provider request. Automatic rounds stopped.",
}


def all_seat_connections_failed(records) -> bool:
    if not records:
        return False
    for record in records:
        if record.get("status") != "failed":
            return False
        failure = (record.get("provider_diagnostics") or {}).get("failure")
        if not valid_provider_failure(failure) or (
            failure["kind"] != "transport_connection"
            and failure != {"kind": "transport_timeout", "timeout_scope": "connect"}
        ):
            return False
    return True


def _stability_digest(decision):
    from wairu.sessions.journal import contract_digest

    if (decision.get("status") not in {"advisory", "unresolved"}
            or not decision.get("seats") or decision.get("source_refresh")):
        return None
    if (agenda := decision.get("facilitation")) and (agenda.get("status") != "published" or agenda.get("challenges")):
        return None
    votes = []
    for row in decision["seats"]:
        if row.get("status") != "voted" or row.get("evidence_requests") or not (identity := model_identity(row)):
            return None
        ballot = row["ballot"]
        if ballot["choice"] is None:
            return None
        citations = sorted({tuple(citation[key] for key in ("field", "entry_id", "start", "end", "quote_sha256"))
                            for citation in row.get("source_citations", ())})
        votes.append({
            "seat": row["seat"], "route": row["resolved"], "model": identity, "choice": ballot["choice"],
            "objection": " ".join(ballot["strongest_objection"].split()),
            "verification": " ".join(ballot["verification"].split()),
            "assessment": row.get("evidence_assessment"),
            "citations": citations,
            **({"rationale": " ".join(ballot["rationale"].split())} if not citations else {}),
        })
    return contract_digest({
        "question": decision["question"], "options": decision["options"],
        "brief_revision": decision.get("brief_revision"), "source_packet_sha256": decision.get("source_packet_sha256"),
        "recommendation": decision["recommendation"], "status": decision["status"],
        "quorum": decision.get("quorum"),
        "voting_order": (decision.get("voting_order") or {}).get("seats"),
        "votes": sorted(votes, key=lambda row: row["seat"]),
    })


def stable_round_evidence(decisions, threshold):
    """Return a proof only for a consecutive, complete run of comparable seals."""
    if not threshold or len(decisions) < threshold:
        return None
    digest = _stability_digest(decisions[-1])
    if digest is None or any(_stability_digest(row) != digest for row in decisions[-threshold:-1]):
        return None
    return {"round_count": threshold, "state_sha256": digest}


def completed_recommendation(report: dict) -> bool:
    return (
        report["status"] == "advisory" and bool(report.get("recommendation"))
        and (report.get("decision_stage") or {}).get("state", "complete") == "complete"
        and not (report.get("ended_by_owner") or report.get("ended_by_pause"))
    )


def ranked_dispatch_refused(decision: dict) -> bool:
    return (decision.get("facilitation") or {}).get("status") == RANKED_SEARCH_REVOKED or any(
        row["status"] == RANKED_SEARCH_REVOKED for row in decision.get("seats", ())
    )


def terminal_seal(body: dict, rounds: int) -> bool:
    decision = body.get("decision", {})
    if decision.get("stop_reason") == RANKED_SEARCH_REVOKED:
        if not ranked_dispatch_refused(decision):
            raise ValueError("The Council revocation stop differs from its sealed request outcomes")
        return True
    if decision.get("stop_reason") == TRANSPORT_FAILURE_STOP:
        if (body["round"] >= rounds or decision.get("status") != "unresolved"
                or not all_seat_connections_failed(decision.get("seats"))):
            raise ValueError("The council stop reason differs from its sealed seat outcomes")
        return True
    if decision.get("stop_reason") == STABLE_ROUND_STOP:
        proof = decision.get("round_stability")
        if (not isinstance(proof, dict) or proof.keys() != {"round_count", "state_sha256"}
                or type(proof["round_count"]) is not int or not 2 <= proof["round_count"] <= body["round"] < rounds
                or not (digest := _stability_digest(decision)) or proof["state_sha256"] != digest):
            raise ValueError("The council stability stop differs from its sealed seat outcomes")
        return True
    return body["round"] == rounds or decision.get("decision_stage", {}).get("state") == "incomplete"
