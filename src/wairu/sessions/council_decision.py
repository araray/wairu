"""Fixed advisory decision methods over the council's recorded rounds."""

from __future__ import annotations


def council_quorum(policy: dict, seats: list[str]) -> dict:
    """Validate a preset's quorum and freeze required seats in roster order."""
    if not isinstance(policy, dict) or not policy or policy.keys() - {"minimum_votes", "required_seats"}:
        raise ValueError("Council quorum accepts minimum_votes and required_seats")
    majority = len(seats) // 2 + 1
    minimum = policy.get("minimum_votes", majority)
    if type(minimum) is not int or not majority <= minimum <= len(seats):
        raise ValueError(f"Council quorum minimum_votes must be an integer from {majority} to {len(seats)}")
    required = policy.get("required_seats", [])
    if not isinstance(required, list) or any(not isinstance(seat, str) or seat not in seats for seat in required):
        raise ValueError("Council quorum required_seats must name voting seats in the roster")
    if len(set(required)) != len(required):
        raise ValueError("Council quorum required_seats must be unique")
    return {"minimum_votes": minimum, "required_seats": [seat for seat in seats if seat in required]}


def format_quorum(quorum: dict) -> str:
    required = ", ".join(quorum["required_seats"])
    return f"Quorum · {quorum['minimum_votes']} votes" + (f" · required {required}" if required else "")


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
            "diversity_shortfall": votes >= minimum and any(value < 2 for value in counts.values()),
            **counts,
        })
    return {"minimum_votes": minimum, "required_seats": [seat_id(name) for name in required], "choices": choices}


def quorum_explanation(quorum, *, option_label=str, seat_label=str):
    """Format only the binding quorum conditions for supported choices."""
    lines = [format_quorum({**quorum, "required_seats": [seat_label(seat) for seat in quorum["required_seats"]]})]
    for choice in quorum["choices"]:
        if not choice["votes"]:
            continue
        reasons = []
        if short := choice["votes_short"]:
            reasons.append(f"{short} more {'vote' if short == 1 else 'votes'} needed")
        if missing := choice["missing_required_seats"]:
            reasons.append("missing support from " + ", ".join(seat_label(seat) for seat in missing))
        if choice["diversity_shortfall"]:
            if choice.get("distinct_model_identities", 2) < 2:
                count = choice["distinct_model_identities"]
                reasons.append(f"{count} distinct model {'identity' if count == 1 else 'identities'} · need 2")
            else:
                reasons.append("fewer than 2 distinct serving routes")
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


def model_identity(record: dict) -> tuple[str, str]:
    adapter, _, model = record["resolved"].partition(":")
    if proof := record.get("openrouter_spend"):
        return "openrouter", proof.get("billed_model") or record.get("reported_model") or model
    return adapter, record.get("reported_model") or model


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
    if method == "paired" and number == 1 and len({model_identity(row) for row in valid}) != 2:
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


def terminal_seal(body: dict, rounds: int) -> bool:
    return body["round"] == rounds or body["decision"].get("decision_stage", {}).get("state") == "incomplete"
