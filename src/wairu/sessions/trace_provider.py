"""Metadata-only projection of llmcore's call-local provider observations."""

from __future__ import annotations

import re

from wairu.sessions.headless_prompt import validate_prepared_system
from wairu.sessions.provider_failure import (
    CONNECTION_SCOPE_FIELD,
    valid_route_connection_scope,
    valid_route_transport_failure,
    valid_stream_error_status,
)
from wairu.sessions.trace_context import (
    context_summary,
    validate_draft_difference,
    validate_manifest,
)
from wairu.sessions.trace_council_inputs import (
    CODE_SEARCH_RANKS,
    COUNCIL_MEMORY_INPUT,
    VOTER_PRIOR_BALLOTS,
    validate_code_search_ranks,
    validate_council_input_basis,
    validate_council_input_matches,
    validate_council_memory_input,
    validate_facilitator_input_basis,
    validate_voter_prior_ballots,
)
from wairu.sessions.trace_council_wire import (
    PREPARED_BALLOTS,
    PREPARED_FINDINGS,
    PREPARED_MEMORY,
    PREPARED_PASSAGES,
    PREPARED_VOTER_BALLOTS,
    validate_prepared_ballots,
    validate_prepared_findings,
    validate_prepared_memory,
    validate_prepared_passages,
)
from wairu.sessions.trace_feedback import validate_feedback_matches
from wairu.sessions.trace_worker_inputs import WORKER_PREPARED_MEMORY, validate_worker_input_matches

_IDENTITY = re.compile(r"[0-9a-f]{32}")
_DESTINATION = "destination_revision"
_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@+#-]{0,199}")
_PHASE_ORDER = {
    "resolved": 0, "adapter_entered": 1, "stream_opened": 2, "stream_consumed": 3,
    "budget_denied": 4, "sdk_entered": 4, "sdk_returned": 5, "schedule_releasing": 6, "finished": 7,
}
_OUTCOMES = frozenset({
    "returned", "failed", "cancelled", "closed", "schedule_denied", "schedule_release_failed",
    "budget_denied", "unconfirmed",
})
_ROUTE = ("provider", "configured_instance", "model", "requested_pool")
_LABELS = (*_ROUTE, "reported_model")
_COUNTS = ("messages", "tools", "prompt_tokens", "completion_tokens", "cached_prompt_tokens", "reasoning_tokens", "chunks")
_PREFLIGHT = ("required_input_tokens", "available_input_tokens")
_PREFLIGHT_SOURCE = "required_context_source"
_PREFLIGHT_SOURCE_V2 = "required_context_source_v2"
NATIVE_INPUT_PHASE = "native_input_prepared"
BUDGET_ADMISSION_PHASES = {"sdk_entered": "admitted", "budget_denied": "denied"}
_NAMES = {
    "provider_request": "request_id", "provider_attempt": "attempt_id",
    "route_ordinal": "ordinal", "observation_sequence": "sequence", "observed_ns": "elapsed_ns",
    **{name: name for name in (
        "phase", "streaming", "dropped_before", "reservation_id", "status_code", "status_source", "outcome",
        *_LABELS, _PREFLIGHT_SOURCE,
        *_COUNTS, *_PREFLIGHT, _DESTINATION, "http_observation", "budget_admission_ns",
    )},
}


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**63 - 1


def _identity(value):
    return isinstance(value, str) and bool(_IDENTITY.fullmatch(value))


def provider_fields(observation):
    """Project an explicit allowlist even if the producer adds other fields."""
    fields = {key: value for key, name in _NAMES.items() if (value := getattr(observation, name, None)) is not None}
    if (native := getattr(observation, "native_input", None)) is not None:
        fields["native_input"] = {key: getattr(native, key, None)
                                  for key in ("version", "exchange", "input_tokens", "input_bytes")}
    if (failure := getattr(observation, "transport_failure", None)) is not None:
        diagnosis = {"kind": getattr(failure, "kind", None)}
        if (scope := getattr(failure, "timeout_scope", None)) is not None:
            diagnosis["timeout_scope"] = scope
        if fields.get("phase") == "finished" and valid_route_transport_failure(
            diagnosis, fields.get("outcome"), fields.get("status_code"),
        ):
            fields["transport_failure"] = diagnosis
            scope = getattr(failure, "connection_scope", None)
            if valid_route_connection_scope(scope, fields):
                fields[CONNECTION_SCOPE_FIELD] = scope
    if fields.get(_PREFLIGHT_SOURCE) in ("request_guidance", "chat_request"):
        fields[_PREFLIGHT_SOURCE_V2] = fields.pop(_PREFLIGHT_SOURCE)
    _validate_provider_fields(fields)
    return fields


def validate_scope(row):
    attempt = row.get("attempt")
    if not _integer(attempt, 1):
        raise ValueError("Invalid provider trace host attempt")
    fields = {"attempt": attempt}
    if "participant" in row:
        role = row["participant"]
        if role not in ("seat", "facilitator") or not all(
            _integer(row.get(k), 1) for k in ("round", "brief_revision")
        ):
            raise ValueError("Invalid provider trace participant")
        fields.update(participant=role, round=row["round"], brief_revision=row["brief_revision"])
        if role == "seat":
            if not _integer(row.get("seat"), 1):
                raise ValueError("Invalid provider trace seat")
            fields["seat"] = row["seat"]
            if "phase_sequence" in row:
                if not _integer(row["phase_sequence"], 1):
                    raise ValueError("Invalid Council phase sequence")
                fields["phase_sequence"] = row["phase_sequence"]
    return fields


def validate_provider_fields(row):
    fields = {key: value for key, value in row.items()
              if (key in _NAMES or key in {_PREFLIGHT_SOURCE_V2, "native_input", "transport_failure", CONNECTION_SCOPE_FIELD})
              and value is not None}
    _validate_provider_fields(fields)
    if _PREFLIGHT_SOURCE_V2 in fields:
        fields[_PREFLIGHT_SOURCE] = fields.pop(_PREFLIGHT_SOURCE_V2)
    return fields


def valid_native_input(value):
    return (
        isinstance(value, dict) and value.keys() == {"version", "exchange", "input_tokens", "input_bytes"}
        and type(value["version"]) is int and value["version"] == 1
        and _integer(value["exchange"], 1) and value["exchange"] <= 8
        and _integer(value["input_tokens"], 1) and _integer(value["input_bytes"], value["input_tokens"])
    )


def _validate_provider_fields(row):
    if (
        not _identity(row.get("provider_request"))
        or not _identity(row.get("provider_attempt"))
        or not all(_integer(row.get(k), 1) for k in ("route_ordinal", "observation_sequence"))
        or not _integer(row.get("observed_ns"))
        or not _integer(row.get("dropped_before"))
        or row["dropped_before"] >= row["observation_sequence"]
        or type(row.get("streaming")) is not bool
        or not isinstance(row.get("phase"), str) or row["phase"] not in (*_PHASE_ORDER, NATIVE_INPUT_PHASE)
    ):
        raise ValueError("Invalid provider observation identity or boundary")
    for name in _LABELS:
        value = row.get(name)
        if value is not None and (not isinstance(value, str) or not _LABEL.fullmatch(value) or "://" in value):
            raise ValueError("Invalid provider route label")
    for name in _COUNTS:
        if row.get(name) is not None and not _integer(row[name]):
            raise ValueError("Invalid provider observation count")
    if "reasoning_tokens" in row and (
        row["phase"] not in {"sdk_returned", "finished"} or row["reasoning_tokens"] > row.get("completion_tokens", -1)
    ):
        raise ValueError("Provider reasoning tokens require a measured completion")
    if "budget_admission_ns" in row and (
        row["phase"] not in BUDGET_ADMISSION_PHASES or row.get("reservation_id") is None
        or not _integer(row["budget_admission_ns"]) or row["budget_admission_ns"] > row["observed_ns"]
    ):
        raise ValueError("Invalid guarded budget admission timing")
    if row["phase"] == NATIVE_INPUT_PHASE:
        if not valid_native_input(row.get("native_input")):
            raise ValueError("Invalid native input estimate")
    elif "native_input" in row:
        raise ValueError("Invalid native input estimate boundary")
    outcome = row.get("outcome")
    if row["phase"] == "finished":
        if not isinstance(outcome, str) or outcome not in _OUTCOMES:
            raise ValueError("Invalid provider observation outcome")
    elif outcome is not None:
        raise ValueError("Only a terminal provider observation has an outcome")
    if (row["phase"].startswith("stream_") and not row["streaming"]) or (
        row["phase"] in {"sdk_entered", "sdk_returned", "budget_denied"} and row["streaming"]
        and row.get("reservation_id") is None
    ) or (row["phase"] == "schedule_releasing" and row["streaming"]):
        raise ValueError("Invalid provider stream boundary")
    status = row.get("status_code")
    if status is not None and (type(status) is not int or not 100 <= status <= 599):
        raise ValueError("Invalid provider observation status")
    if "status_source" in row and not (
        row["phase"] == "finished" and row["streaming"] and outcome == "unconfirmed" and valid_stream_error_status(row)
    ):
        raise ValueError("Invalid provider stream status")
    if "transport_failure" in row and (
        row["phase"] != "finished" or not valid_route_transport_failure(row["transport_failure"], outcome, status)
    ):
        raise ValueError("Invalid provider transport failure")
    if CONNECTION_SCOPE_FIELD in row and not valid_route_connection_scope(row[CONNECTION_SCOPE_FIELD], row):
        raise ValueError("Invalid provider connection scope")
    if row.get("reservation_id") is not None and not _identity(row["reservation_id"]):
        raise ValueError("Invalid provider reservation identity")
    if (destination := row.get(_DESTINATION)) is not None and (
        not isinstance(destination, str) or not re.fullmatch(r"[0-9a-f]{64}", destination)
    ):
        raise ValueError("Invalid provider destination revision")
    if (service := row.get("http_observation")) is not None and (
        row["phase"] != "adapter_entered" or service not in ("enabled", "unsupported")
    ):
        raise ValueError("Invalid HTTP observer capability")
    required, available = (row.get(key) for key in _PREFLIGHT)
    if (required is not None or available is not None) and (
        not _integer(required, 1) or not _integer(available) or available >= required
        or outcome != "failed" or status is not None or row.get("reservation_id") is not None
    ):
        raise ValueError("Invalid required feedback preflight")
    source = row.get(_PREFLIGHT_SOURCE)
    extended = row.get(_PREFLIGHT_SOURCE_V2)
    if (source is not None and (source != "history_handoff" or required is None)) or (
        extended is not None and (extended not in ("request_guidance", "chat_request") or source is not None or required is None)
    ):
        raise ValueError("Invalid required context source")


class ProviderProjection:
    def __init__(self, *, include_context=False):
        self.include_context = include_context
        self.requests = {}
        self.attempts = {}
        self.unavailable = []
        self.missing = 0

    def accept(self, row):
        scope = validate_scope(row)
        if row["kind"] == "provider.unavailable":
            self.unavailable.append(scope)
            return
        event = validate_provider_fields(row)
        request = event["provider_request"]
        sequence = event["observation_sequence"]
        elapsed = event["observed_ns"]
        ordinal, attempt = event["route_ordinal"], event["provider_attempt"]
        prior = self.requests.get(request)
        if prior:
            last_sequence, last_elapsed, last_ordinal, last_attempt, prior_scope = prior
            if (
                sequence <= last_sequence or elapsed < last_elapsed or ordinal < last_ordinal
                or (ordinal == last_ordinal and attempt != last_attempt) or prior_scope != scope
            ):
                raise ValueError("Inconsistent provider request observation")
        else:
            last_sequence = 0
        self.requests[request] = (sequence, elapsed, ordinal, attempt, scope)
        self.missing += sequence - last_sequence - 1
        route = {key: event.get(key) for key in _ROUTE}
        item = self.attempts.setdefault(attempt, {
            **scope, "provider_request": request, "provider_attempt": attempt,
            "route_ordinal": ordinal, **route, "streaming": event["streaming"],
            "representation": "semantic_metadata", "phases": [],
            "outcome": "unconfirmed", "duration_ns": None, "finished": False,
        })
        phase = event["phase"]
        if (
            item["provider_request"] != request or item["route_ordinal"] != ordinal
            or any(item[key] != route[key] for key in _ROUTE)
            or item["streaming"] != event["streaming"]
            or (phase != NATIVE_INPUT_PHASE and item["phases"]
                and _PHASE_ORDER[phase] <= _PHASE_ORDER[item["phases"][-1]])
        ):
            raise ValueError("Inconsistent provider attempt observation")
        if phase == NATIVE_INPUT_PHASE:
            estimate = event["native_input"]
            if item["finished"] or estimate["exchange"] <= item.get("native_input", {}).get("exchange", 0):
                raise ValueError("Inconsistent native input estimate order")
            item.setdefault("native_inputs", []).append(estimate)
            item["native_input"] = estimate
            item["producer_dropped_before"] = event["dropped_before"]
            return
        item["phases"].append(phase)
        if phase == "resolved":
            item["resolved_ns"] = elapsed
        if phase == "finished":
            item.update(finished=True, outcome=event["outcome"])
            if item.get("resolved_ns") is not None:
                item["duration_ns"] = elapsed - item["resolved_ns"]
        if "required_input_tokens" in event and any(
            captured != "resolved" for captured in item["phases"][:-1]
        ):
            raise ValueError("Required feedback preflight followed adapter entry")
        if _DESTINATION in event and _DESTINATION in item and event[_DESTINATION] != item[_DESTINATION]:
            raise ValueError("Inconsistent provider destination revision")
        if "reservation_id" in event and "reservation_id" in item and event["reservation_id"] != item["reservation_id"]:
            raise ValueError("Inconsistent provider reservation")
        for key in (*_COUNTS, *_PREFLIGHT, _PREFLIGHT_SOURCE, "reported_model", "reservation_id", "status_code",
                    "status_source", _DESTINATION, "http_observation", "transport_failure", CONNECTION_SCOPE_FIELD,
                    "budget_admission_ns"):
            if key in event:
                item[key] = event[key]
        participant = scope.get("participant")
        if CODE_SEARCH_RANKS in row and (
            participant != "seat" or phase != "resolved" or "council_input_basis" not in row
        ):
            raise ValueError("Code search ranks require a recorded Council seat grant")
        if COUNCIL_MEMORY_INPUT in row:
            if participant != "seat" or phase != "resolved" or "council_input_basis" not in row:
                raise ValueError("Private memory requires a recorded Council seat admission")
            memory = validate_council_memory_input(row[COUNCIL_MEMORY_INPUT])
            if self.include_context:
                item[COUNCIL_MEMORY_INPUT] = memory
        if VOTER_PRIOR_BALLOTS in row and (
            participant != "seat" or phase != "resolved" or "council_input_basis" not in row
        ):
            raise ValueError("Prior ballots require a recorded Council seat admission")
        if PREPARED_BALLOTS in row and participant != "facilitator":
            raise ValueError("Prepared ballots require a facilitator attempt")
        if PREPARED_VOTER_BALLOTS in row and participant != "seat":
            raise ValueError("Prepared voter ballots require a seat attempt")
        if PREPARED_FINDINGS in row and participant not in ("seat", "facilitator"):
            raise ValueError("Prepared blind findings require a Council participant")
        if PREPARED_MEMORY in row and (
            participant != "seat" or (self.include_context and COUNCIL_MEMORY_INPUT not in item)
        ):
            raise ValueError("Prepared lessons require a recorded private Council seat admission")
        for role, prefix, validate_basis in (
            ("seat", "council_input", validate_council_input_basis),
            ("facilitator", "facilitator_input", validate_facilitator_input_basis),
        ):
            basis_key, matches_key = f"{prefix}_basis", f"{prefix}_matches"
            if basis_key in row:
                if scope.get("participant") != role or phase != "resolved":
                    raise ValueError("Invalid council input admission boundary")
                basis = validate_basis(row[basis_key])
                if role == "facilitator" and basis["source_round"] + 1 != scope["round"]:
                    raise ValueError("Facilitator inputs refer to a different source round")
                if self.include_context:
                    item[basis_key] = basis
                if role == "seat" and CODE_SEARCH_RANKS in row:
                    ranks = validate_code_search_ranks(row[CODE_SEARCH_RANKS], basis["passages"])
                    if self.include_context:
                        item[CODE_SEARCH_RANKS] = ranks
                if role == "seat" and VOTER_PRIOR_BALLOTS in row:
                    prior = validate_voter_prior_ballots(
                        row[VOTER_PRIOR_BALLOTS], basis["seat_started_sequence"], scope["round"],
                    )
                    if self.include_context:
                        item[VOTER_PRIOR_BALLOTS] = prior
                item["council_inputs_available"] = True
            if matches_key in row:
                if scope.get("participant") != role or phase != "adapter_entered":
                    raise ValueError("Invalid council input observation boundary")
                matches = validate_council_input_matches(row[matches_key], event.get("messages"))
                if self.include_context:
                    item[matches_key] = matches
            for key, validate in (
                (PREPARED_PASSAGES, validate_prepared_passages),
                (PREPARED_FINDINGS, validate_prepared_findings),
                (PREPARED_MEMORY, validate_prepared_memory),
                (PREPARED_BALLOTS if role == "facilitator" else PREPARED_VOTER_BALLOTS, validate_prepared_ballots),
            ):
                if key not in row or participant != role:
                    continue
                if (phase != "adapter_entered" or matches_key not in row
                        or row[matches_key]["query"]["status"] not in ("matched", "changed")):
                    raise ValueError("Prepared council evidence requires a checked adapter query")
                evidence = validate(row[key])
                if self.include_context:
                    item[key] = evidence
        context = None
        if "context_manifest" in row:
            if phase != "adapter_entered":
                raise ValueError("Invalid context manifest boundary")
            context = validate_manifest(row["context_manifest"])
            item["context"] = context_summary(context)
            if self.include_context:
                item["context_manifest"] = context
        if {"worker_input_matches", "worker_history_matches"} & row.keys():
            if phase != "adapter_entered":
                raise ValueError("Invalid prepared worker input boundary")
            handoff = context.get("history_handoff") if context else None
            matches = row.get("worker_input_matches")
            if isinstance(matches, dict) and "worker_history_matches" in row:
                matches = {**matches, "history": row["worker_history_matches"]}
            item["worker_input_matches"] = validate_worker_input_matches(
                matches, event.get("messages"), handoff_position=handoff["position"] if handoff else None,
            )
        if WORKER_PREPARED_MEMORY in row:
            if (participant is not None or phase != "adapter_entered" or "worker_input_matches" not in row
                    or item["worker_input_matches"]["query"]["status"] not in ("matched", "changed")):
                raise ValueError("Prepared worker lessons require a checked adapter query")
            item[WORKER_PREPARED_MEMORY] = validate_prepared_memory(row[WORKER_PREPARED_MEMORY])
        if "feedback_matches" in row:
            if phase != "adapter_entered":
                raise ValueError("Invalid prepared feedback observation boundary")
            item["feedback_matches"] = validate_feedback_matches(row["feedback_matches"], event.get("messages"))
        if "headless_system" in row:
            if phase != "adapter_entered":
                raise ValueError("Invalid headless system observation boundary")
            item["headless_system"] = validate_prepared_system(row["headless_system"], event.get("messages"))
        if "draft_context" in row:
            if phase != "adapter_entered":
                raise ValueError("Invalid draft context observation boundary")
            item["draft_context"] = validate_draft_difference(row["draft_context"])
        item["producer_dropped_before"] = event["dropped_before"]

    def result(self):
        return {
            "provider_attempts": [
                {**item, "phases": list(item["phases"]),
                 **({"native_inputs": list(item["native_inputs"])} if "native_inputs" in item else {})}
                for item in self.attempts.values()
            ],
            "provider_capture": {
                "missing_observations": self.missing,
                "unavailable_calls": list(self.unavailable),
            },
        }
