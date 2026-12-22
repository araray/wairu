"""Keep bounded provider outcomes next to the recorded model admission."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import secrets
import sqlite3
import threading
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
from time import monotonic_ns
from uuid import UUID

from wairu.sessions.conversation_index import coding_turn, conversation_positions
from wairu.sessions.journal import SessionJournal, UninitializedJournal, drain_write, format_elapsed_us
from wairu.sessions.provider_failure import (
    CONNECTION_SCOPE_FIELD,
    format_provider_failure,
    format_provider_status,
    format_route_transport_failure,
    provider_failure_metadata,
    route_transport_diagnosis,
    valid_provider_failure,
    valid_route_connection_scope,
    valid_route_transport_failure,
    valid_stream_error_status,
)
from wairu.sessions.recorded_http import (
    format_wire,
    summarize_wire,
    valid_wire,
    valid_wire_transfers,
    wire_transfers,
)
from wairu.sessions.swarm_scheduling import observe_schedule_wait, observe_swarm_budget_request
from wairu.sessions.trace_context import (
    _SOURCE_LABELS,
    context_packing_fields,
    context_packing_rows,
    observed_packing_fields,
    preparation_source_delta,
    valid_context_packing,
)
from wairu.sessions.trace_http import HttpProjection, http_fields
from wairu.sessions.trace_provider import (
    BUDGET_ADMISSION_PHASES,
    NATIVE_INPUT_PHASE,
    _PHASE_ORDER,
    provider_fields,
    valid_native_input,
)
from wairu.sessions.trace_worker_inputs import MAX_FEEDBACK

logger = logging.getLogger(__name__)
DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE = 8
_active: ContextVar[ProviderObservation | None] = ContextVar("recorded_provider_observation", default=None)
_activity = ContextVar("recorded_provider_activity", default=None)
_accounting_wait = ContextVar("recorded_accounting_wait", default=None)
_checkpoint_batch: ContextVar[_OpenCheckpointBatch | None] = ContextVar("provider_checkpoint_batch", default=None)
_LIMIT = 8
_TRANSFER_INTERVAL = 1.0
_OPEN_CHECKPOINT_TIMEOUT = 0.25
_FINAL_CHECKPOINT_TIMEOUT = 5.0
_MAX_PHASES = max(_PHASE_ORDER.values()) + 1
_PREPARED_LABELS = {
    "messages": "messages", "tools": "tool declarations", "estimated_input_tokens": "estimated input tokens",
    "context_capacity_tokens": "available input tokens",
}
_ROUTE_ATTACHMENTS = {
    "wire_transfers": "http_transfers",
    "dispatch_timing": "dispatch_timing",
    "client_timing": "client_timing",
    "context_packing": "context_packing",
    "stream_activity": "stream_activity",
    "stream_drain": "stream_drain",
    "native_input": "native_input",
    "route_transport_failures": "transport_failure",
    "route_connection_scopes": CONNECTION_SCOPE_FIELD,
    "buffered_no_send_scopes": "buffered_no_send",
    "numbered_feedback": "numbered_feedback",
    "budget_admission": "budget_admission",
}
_ATTACHED_FIELDS = frozenset(_ROUTE_ATTACHMENTS.values())
_STREAM_PAYLOAD_FIELDS = {"reasoning": "reasoning_chunks", "text": "text_chunks", "tool_call": "tool_call_chunks"}
_STREAM_COUNTS = ("chunks", *_STREAM_PAYLOAD_FIELDS.values(), "usage_chunks")
TURN_ATTEMPTS_SCHEMA = "wairu.turn.attempts.v1"
_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@+#-]{0,199}")
_OUTCOMES = {
    "returned": "returned", "failed": "failed", "cancelled": "cancelled", "closed": "stream closed",
    "schedule_denied": "scheduling denied", "schedule_release_failed": "scheduler release failed",
    "budget_denied": "budget denied", "unconfirmed": "outcome unconfirmed",
}
_PHASE_LABELS = {
    "resolved": "route resolved", "adapter_entered": "adapter entered", "budget_denied": "budget denied",
    "sdk_entered": "SDK admitted", "sdk_returned": "SDK returned", "stream_opened": "stream opened",
    "stream_consumed": "stream consumption started", "schedule_releasing": "releasing provider slot",
    "finished": "observation finished",
}


@dataclass(frozen=True)
class RecordedProviderAttempt:
    turn_id: str
    request_sequence: int
    step: int
    started_at: str
    route: dict
    omitted_routes: int
    first_stream_text_ns: int | None = None


class ProviderObservation:
    """Collect bounded observations for one dispatched model request."""

    def __init__(self, checkpoint, *, first_text=None, on_stream_drain=None, prepared_counts=False, started_ns=None,
                 feedback_probe=None):
        self.resolved = None
        self._current = None
        self._numbered_feedback = None
        self._checkpoint = checkpoint
        self.first_text = first_text
        self._on_stream_drain = on_stream_drain
        self.prepared_counts = prepared_counts
        self.started_ns = started_ns
        self.feedback_probe = feedback_probe
        self.routes = deque(maxlen=_LIMIT)
        self.count = 0
        self._wire = HttpProjection()
        self._wire_capability = None

    def observe(self, event, *, feedback_probe=None):
        try:
            fields = provider_fields(event)
        except ValueError:
            return
        identity = fields["provider_request"], fields["provider_attempt"]
        stamp = fields["observed_ns"]
        phase = fields["phase"]
        if phase == "resolved":
            self.resolved = identity, stamp
            self._numbered_feedback = None
            self._wire.attempts.clear()
            self._wire_capability = None
            self._current = {
                "instance": fields.get("configured_instance") or fields.get("provider"),
                "model": fields.get("model"), "outcome": "unconfirmed",
                "phases": [{"phase": phase, "elapsed_ns": 0}],
            }
            if self.started_ns is not None:
                self._current["dispatch_timing"] = {"resolved_ns": monotonic_ns() - self.started_ns}
            self._publish()
            return
        active = self.resolved and self.resolved[0] == identity
        if phase == NATIVE_INPUT_PHASE:
            estimate = fields["native_input"]
            if active and estimate["exchange"] > self._current.get("native_input", {}).get("exchange", 0):
                self._current["native_input"] = estimate
                self._publish()
            return
        if phase != "finished":
            if active and self._advance_phase(phase, stamp):
                if phase == "adapter_entered":
                    self._wire_capability = fields.get("http_observation")
                    messages = fields.get("messages")
                    if feedback_probe is not None:
                        from wairu.sessions.trace_feedback import matched_numbered_feedback

                        self._numbered_feedback = matched_numbered_feedback(
                            getattr(event, "context_manifest", None), messages, feedback_probe,
                        )
                    packing = observed_packing_fields(getattr(event, "context_packing", None), messages)
                    if not packing:
                        packing = context_packing_fields(getattr(event, "context_manifest", None), messages)
                    if counts := _prepared_counts(fields, event, packing):
                        self._current["prepared_context"] = counts
                    if packing:
                        self._current["context_packing"] = packing
                    if timing := self._current.get("dispatch_timing"):
                        self._current["dispatch_timing"] = {**timing, "adapter_entered_ns": monotonic_ns() - self.started_ns}
                if "budget_admission_ns" in fields:
                    admission = {"state": BUDGET_ADMISSION_PHASES[phase], "elapsed_ns": fields["budget_admission_ns"]}
                    if _valid_budget_admission(admission, self._current["phases"]):
                        self._current["budget_admission"] = admission
                self._publish()
            return
        route = {
            "instance": fields.get("configured_instance") or fields.get("provider"),
            "model": fields.get("model"), "outcome": fields["outcome"],
        }
        if active and stamp >= self.resolved[1]:
            route["duration_ns"] = stamp - self.resolved[1]
            if self._advance_phase(phase, stamp):
                route["phases"] = self._current["phases"]
                if "context_packing" in self._current:
                    route["context_packing"] = self._current["context_packing"]
                if "stream_activity" in self._current:
                    route["stream_activity"] = self._current["stream_activity"]
                if "budget_admission" in self._current:
                    route["budget_admission"] = self._current["budget_admission"]
                if drain := self._current.get("stream_drain"):
                    route["stream_drain"] = {**drain, "finish_ns": monotonic_ns() - self.started_ns}
            if "prepared_context" in self._current:
                route["prepared_context"] = self._current["prepared_context"]
            if "native_input" in self._current:
                route["native_input"] = self._current["native_input"]
            if "phases" in route and "dispatch_timing" in self._current:
                route["dispatch_timing"] = self._current["dispatch_timing"]
            if "phases" in route and "client_timing" in self._current:
                route["client_timing"] = self._current["client_timing"]
            if self._numbered_feedback and route["outcome"] == "returned" and "phases" in route:
                route["numbered_feedback"] = self._numbered_feedback
        for key in ("status_code", "status_source", "transport_failure", CONNECTION_SCOPE_FIELD):
            if key in fields:
                route[key] = fields[key]
        if active:
            self._attach_wire(route, self._wire.attempts.pop(identity[1], None))
            self._current = self.resolved = None
            self._numbered_feedback = None
        if _valid_route(route):
            self.count += 1
            self.routes.append(route)
            self._publish()

    def _advance_phase(self, phase, stamp):
        elapsed = stamp - self.resolved[1]
        phases = self._current["phases"]
        last = phases[-1]
        if elapsed < last["elapsed_ns"] or _PHASE_ORDER[phase] <= _PHASE_ORDER[last["phase"]]:
            return False
        # A published checkpoint can still be waiting for the journal writer.
        self._current["phases"] = [*phases, {"phase": phase, "elapsed_ns": elapsed}]
        return True

    def observe_http(self, event):
        if self._wire_capability != "enabled" or self.resolved is None:
            return
        try:
            fields = http_fields(event)
            identity = fields["provider_request"], fields["provider_attempt"]
            if self.resolved[0] == identity:
                # The producer's drop counter belongs to the combined callback.
                # Gaps in our own projection are determined by sequence.
                self._wire.accept({**fields, "http_dropped_before": 0}, {})
                self._publish(progress=fields["http_phase"] == "progress")
        except (TypeError, ValueError):
            self._wire.attempts.clear()
            self._wire_capability = None

    def observe_response_progress(self, event):
        if self._wire_capability != "enabled" or self.resolved is None:
            return
        identity, _ = self.resolved
        if identity != (event.request_id, event.attempt_id) or type(event.exchange) is not int:
            return
        evidence = self._wire.attempts.get(identity[1], {})
        exchange = evidence.get("exchanges", {}).get(event.exchange)
        if exchange is None or "headers" not in exchange or "end" in exchange:
            return
        fields = {key: getattr(event, key) for key in ("elapsed_ns", "byte_count", "fragments")}
        if not all(type(value) is int and 0 <= value < 2**63 for value in fields.values()):
            return
        samples = exchange["response_samples"]
        previous = exchange.get("live_response_progress") or (samples[-1] if samples else {})
        if (
            fields["elapsed_ns"] < previous.get("elapsed_ns", exchange["headers"]["elapsed_ns"])
            or fields["fragments"] <= previous.get("fragments", 0)
            or fields["byte_count"] < previous.get("byte_count", 0)
        ):
            return
        exchange["live_response_progress"] = fields
        self._publish(progress=True)

    def observe_stream_activity(self, event):
        if self.resolved is None or self.resolved[0] != (event.request_id, event.attempt_id):
            return
        dispatch = self._current.get("dispatch_timing", {})
        drained = (getattr(event, "drained", False) is True and "adapter_entered_ns" in dispatch
                   and "stream_drain" not in self._current)
        if drained:
            self._current["stream_drain"] = {"at_ns": monotonic_ns() - self.started_ns}
            if self._on_stream_drain is not None:
                self._on_stream_drain()
        sample = {key: getattr(event, key) for key in (*_STREAM_COUNTS, "latest_payload")}
        previous = self._current.get("stream_activity")
        if not _valid_stream_activity(sample) or (previous and (
            sample["chunks"] <= previous["chunks"] or any(sample[key] < previous[key] for key in _STREAM_COUNTS)
        )):
            if drained:
                self._publish()
            return
        self._current["stream_activity"] = sample
        timing = self._current.get("client_timing", {})
        if "first_payload" not in timing and "adapter_entered_ns" in dispatch:
            kinds = [kind for kind, key in _STREAM_PAYLOAD_FIELDS.items() if sample[key]]
            if kinds:
                observed_ns = self._current["stream_drain"]["at_ns"] if drained else monotonic_ns() - self.started_ns
                self._current["client_timing"] = {**timing, "first_payload": {
                    "at_ns": observed_ns, "kinds": kinds,
                }}
        self._publish(progress=not drained)

    def observe_queue_wait(self, instance, model, state):
        route = self._current
        if not route or "dispatch_timing" not in route or (instance, model) != (route["instance"], route["model"]):
            return
        timing = route.get("client_timing", {})
        elapsed = monotonic_ns() - self.started_ns
        if state == "queued" and "queue_wait" not in timing:
            wait = {"state": state, "queued_ns": elapsed}
        elif state in ("admitted", "ended") and (prior := timing.get("queue_wait", {})).get("state") == "queued":
            wait = {**prior, "state": state, "end_ns": elapsed}
        else:
            return
        route["client_timing"] = {**timing, "queue_wait": wait}
        self._publish()

    def _attach_wire(self, route, evidence):
        if wire := summarize_wire(evidence, self._wire_capability):
            route["http"] = wire
            if evidence is not None and (transfers := wire_transfers(evidence)):
                route["http_transfers"] = transfers

    def _publish(self, *, progress=False):
        if summary := self.summary(include_transfers=True):
            self._checkpoint(summary, progress=progress)

    def summary(self, *, include_transfers=False):
        routes, count = list(self.routes), self.count
        if _valid_route(self._current):
            route = dict(self._current)
            self._attach_wire(route, self._wire.attempts.get(self.resolved[0][1]))
            routes.append(route)
            count += 1
        if routes:
            if not include_transfers:
                routes = [_without_transfer(route) for route in routes]
            return {"observed_routes": count, "routes": routes[-_LIMIT:]}
        return None


def _without_transfer(route):
    return {key: value for key, value in route.items() if key != "http_transfers"} if "http_transfers" in route else route


def _valid_dispatch_timing(timing, phases):
    if not isinstance(timing, dict) or not {"resolved_ns"} <= timing.keys() <= {"resolved_ns", "adapter_entered_ns"}:
        return False
    observed = "adapter_entered_ns" in timing
    return (
        all(type(value) is int and 0 <= value < 2**63 for value in timing.values())
        and bool(phases)
        and observed == any(row["phase"] == "adapter_entered" for row in phases)
        and (not observed or timing["resolved_ns"] <= timing["adapter_entered_ns"])
    )


def _valid_budget_admission(timing, phases):
    return (
        isinstance(timing, dict) and timing.keys() == {"state", "elapsed_ns"}
        and type(timing["elapsed_ns"]) is int and timing["elapsed_ns"] >= 0
        and timing["state"] in ("admitted", "denied")
        and any(BUDGET_ADMISSION_PHASES.get(row["phase"]) == timing["state"]
                and timing["elapsed_ns"] <= row["elapsed_ns"] for row in phases or ())
    )


def _valid_client_timing(timing, route):
    if not isinstance(timing, dict) or not timing or not timing.keys() <= {"queue_wait", "first_payload"}:
        return False
    dispatch = route.get("dispatch_timing", {})
    if "queue_wait" in timing:
        wait = timing["queue_wait"]
        if not isinstance(wait, dict) or wait.get("state") not in ("queued", "admitted", "ended"):
            return False
        closed = wait["state"] != "queued"
        if wait.keys() != ({"state", "queued_ns", "end_ns"} if closed else {"state", "queued_ns"}):
            return False
        start = dispatch.get("resolved_ns")
        queued = wait["queued_ns"]
        end = wait.get("end_ns", queued)
        if (start is None or type(queued) is not int or type(end) is not int
                or not start <= queued <= end < 2**63):
            return False
    if "first_payload" in timing:
        payload = timing["first_payload"]
        start = dispatch.get("adapter_entered_ns")
        if (not isinstance(payload, dict) or payload.keys() != {"at_ns", "kinds"} or start is None
                or type(payload["at_ns"]) is not int or not start <= payload["at_ns"] < 2**63):
            return False
        kinds = payload["kinds"]
        counts = route.get("stream_activity", {})
        if (not isinstance(kinds, list) or not 1 <= len(kinds) <= len(_STREAM_PAYLOAD_FIELDS)
                or any(not isinstance(kind, str) or not counts.get(_STREAM_PAYLOAD_FIELDS.get(kind)) for kind in kinds)
                or len(kinds) != len(set(kinds))):
            return False
    return True


def _valid_route_packing(packing, route):
    return (any(row["phase"] == "adapter_entered" for row in route.get("phases", ()))
            and valid_context_packing(packing, route.get("prepared_context", {}).get("messages")))


def _valid_stream_drain(drain, route):
    if not isinstance(drain, dict) or drain.keys() not in ({"at_ns"}, {"at_ns", "finish_ns"}):
        return False
    entered = route.get("dispatch_timing", {}).get("adapter_entered_ns")
    observed = drain["at_ns"]
    finished = drain.get("finish_ns", observed)
    return (entered is not None and type(observed) is int and type(finished) is int
            and entered <= observed <= finished < 2**63
            and ("finish_ns" not in drain or route["phases"][-1]["phase"] == "finished"))


def _valid_stream_activity(sample):
    if not isinstance(sample, dict) or sample.keys() != {*_STREAM_COUNTS, "latest_payload"}:
        return False
    total = sample["chunks"]
    if type(total) is not int or not 0 < total < 2**63:
        return False
    if not all(type(sample[key]) is int and 0 <= sample[key] <= total for key in _STREAM_COUNTS[1:]):
        return False
    latest = sample["latest_payload"]
    if latest is None:
        return not any(sample[key] for key in _STREAM_PAYLOAD_FIELDS.values())
    return isinstance(latest, str) and latest in _STREAM_PAYLOAD_FIELDS and sample[_STREAM_PAYLOAD_FIELDS[latest]] > 0


def _valid_prepared_counts(value):
    return (isinstance(value, dict) and bool(value) and value.keys() <= _PREPARED_LABELS.keys()
            and all(type(count) is int and 0 <= count < 2**63 for count in value.values()))


def _prepared_counts(fields, event, packing):
    counts = {key: fields[key] for key in ("messages", "tools") if key in fields}
    budget = packing.get("estimated_budget")
    if budget is None:
        manifest = getattr(event, "context_manifest", None)
        raw_budget = getattr(manifest, "estimated_budget", ())
        try:
            budget = dict(raw_budget) if isinstance(raw_budget, (dict, tuple)) and len(raw_budget) <= 8 else {}
        except (TypeError, ValueError):
            budget = {}
    for original, name in (
        ("final_token_count", "estimated_input_tokens"), ("available_context_tokens", "context_capacity_tokens"),
    ):
        if type(value := budget.get(original)) is int and 0 <= value < 2**63:
            counts[name] = value
    return counts


def _valid_route(route):
    required = {"instance", "model", "outcome"}
    return (
        isinstance(route, dict)
        and required <= route.keys() <= required | {
            "duration_ns", "status_code", "status_source", "http", "phases", "prepared_context",
        } | _ATTACHED_FIELDS
        and all(isinstance(route[key], str) and _LABEL.fullmatch(route[key]) and "://" not in route[key]
                for key in ("instance", "model"))
        and isinstance(route["outcome"], str) and route["outcome"] in _OUTCOMES
        and ("duration_ns" not in route or (type(route["duration_ns"]) is int and 0 <= route["duration_ns"] < 2**63))
        and ("status_code" not in route or (type(route["status_code"]) is int and 100 <= route["status_code"] <= 599))
        and ("status_source" not in route or (route["outcome"] == "unconfirmed" and valid_stream_error_status(route)))
        and ("transport_failure" not in route or valid_route_transport_failure(
            route["transport_failure"], route["outcome"], route.get("status_code"),
        ))
        and (CONNECTION_SCOPE_FIELD not in route or valid_route_connection_scope(route[CONNECTION_SCOPE_FIELD], route))
        and ("buffered_no_send" not in route or (
            route["buffered_no_send"] in ("connect", "pool") and route["buffered_no_send"] == buffered_no_send_scope(route)
        ))
        and ("http" not in route or valid_wire(route["http"]))
        and ("http_transfers" not in route or valid_wire_transfers(route["http_transfers"], route.get("http")))
        and ("prepared_context" not in route or _valid_prepared_counts(route["prepared_context"]))
        and ("native_input" not in route or valid_native_input(route["native_input"]))
        and ("phases" not in route or _valid_phases(route["phases"], route.get("duration_ns"), route["outcome"]))
        and ("numbered_feedback" not in route or _valid_numbered_feedback(route["numbered_feedback"], route))
        and ("dispatch_timing" not in route or _valid_dispatch_timing(route["dispatch_timing"], route.get("phases")))
        and ("budget_admission" not in route or _valid_budget_admission(route["budget_admission"], route.get("phases")))
        and ("context_packing" not in route or _valid_route_packing(route["context_packing"], route))
        and ("stream_activity" not in route or _valid_stream_activity(route["stream_activity"]))
        and ("stream_drain" not in route or _valid_stream_drain(route["stream_drain"], route))
        and ("client_timing" not in route or _valid_client_timing(route["client_timing"], route))
    )


def buffered_no_send_scope(route):
    """Check whether complete wire observations corroborate a no-send exception."""
    http = route.get("http") or {}
    if (route.get("outcome") != "failed" or "status_code" in route
            or http.get("missing") != 0 or http.get("limited") is not False
            or http.get("exchanges") != [{"exchange": 1, "outcome": "unconfirmed"}]):
        return None
    failure = route.get("transport_failure") or {}
    if failure.get("kind") == "connection" and route.get(CONNECTION_SCOPE_FIELD) == "connect":
        return "connect"
    if failure.get("kind") == "timeout" and failure.get("timeout_scope") in ("connect", "pool"):
        return failure["timeout_scope"]
    return None


def recorded_buffered_no_send(outcome, instance, model, *, certified=True):
    if outcome and outcome["observed_routes"] == 1:
        [route] = outcome["routes"]
        if (route["instance"], route["model"]) == (instance, model):
            return route.get("buffered_no_send") if certified else buffered_no_send_scope(route)
    return None


def _valid_numbered_feedback(values, route):
    return (route["outcome"] == "returned"
            and any(row["phase"] == "adapter_entered" for row in route.get("phases", ()))
            and isinstance(values, list) and 0 < len(values) <= MAX_FEEDBACK
            and all(type(value) is int and 0 < value < 2**63 for value in values)
            and values == sorted(set(values)))


def _valid_phases(phases, duration, outcome):
    if (not isinstance(phases, list) or not 1 <= len(phases) <= _MAX_PHASES
            or phases[0] != {"phase": "resolved", "elapsed_ns": 0}):
        return False
    rank, elapsed = -1, 0
    for row in phases:
        if not isinstance(row, dict) or row.keys() != {"phase", "elapsed_ns"}:
            return False
        phase, stamp = row["phase"], row["elapsed_ns"]
        if (not isinstance(phase, str) or (next_rank := _PHASE_ORDER.get(phase, -1)) <= rank
                or type(stamp) is not int or not elapsed <= stamp < 2**63):
            return False
        rank, elapsed = next_rank, stamp
    if phase == "finished":
        return elapsed == duration
    return duration is None and outcome == "unconfirmed"


def recorded_provider_options(method, options):
    observation = _active.get()
    return observe_provider_options(method, options, observation) if observation is not None else options


@contextmanager
def observe_request_activity(factory, *, accounting_wait=None):
    """Install a volatile observer for native requests in one host operation."""
    token = _activity.set(factory)
    wait_token = _accounting_wait.set(accounting_wait)
    try:
        yield
    finally:
        _accounting_wait.reset(wait_token)
        _activity.reset(token)


def observe_accounting_wait(writer, step, sequence):
    if (observer := _accounting_wait.get()) is not None:
        try:
            observer(writer, step, sequence)
        except Exception as exc:
            logger.debug("Accounting wait observer unavailable (%s)", type(exc).__name__)


def observe_provider_options(method, options, observation: ProviderObservation):
    prior = options.get("attempt_observer")
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    if prior is None and "attempt_observer" not in parameters:
        return options

    policy = options.get("attempt_context")
    prior_http = getattr(policy, "http_observer", None)
    prior_progress = getattr(policy, "http_progress_observer", None)
    prior_stream = getattr(policy, "stream_activity_observer", None)
    attached = False
    feedback_probe = None
    if "attempt_context" in parameters:
        try:
            from llmcore.routing.context_manifest import AttemptContextPolicy
        except ImportError:
            pass
        else:
            if hasattr(AttemptContextPolicy, "http_observer"):
                def observe_http(event):
                    observation.observe_http(event)
                    return prior_http(event) if prior_http is not None else None

                def observe_progress(event):
                    observation.observe_response_progress(event)
                    return prior_progress(event) if prior_progress is not None else None

                def observe_stream(event):
                    observation.observe_stream_activity(event)
                    return prior_stream(event) if prior_stream is not None else None

                can_capture_preparation = hasattr(AttemptContextPolicy, "capture_preparation")
                preparation = {"capture_preparation": True} if can_capture_preparation else {}
                if hasattr(AttemptContextPolicy, "capture_native_input"):
                    preparation["capture_native_input"] = True
                progress = {"http_progress_observer": observe_progress} if hasattr(
                    AttemptContextPolicy, "http_progress_observer",
                ) else {}
                if hasattr(AttemptContextPolicy, "stream_activity_observer"):
                    progress["stream_activity_observer"] = observe_stream
                legacy_manifest = observation.prepared_counts and not can_capture_preparation
                policy = (AttemptContextPolicy(secrets.token_bytes(32), capture_manifest=legacy_manifest,
                                               http_observer=observe_http, **preparation, **progress)
                          if policy is None else replace(
                              policy, http_observer=observe_http,
                              capture_manifest=policy.capture_manifest or legacy_manifest, **preparation, **progress,
                          ))
                attached = True
                if observation.feedback_probe is not None and hasattr(policy, "feedback_probes"):
                    from wairu.sessions.trace_feedback import prepared_feedback_probes

                    probes = prepared_feedback_probes(observation.feedback_probe.feedback, policy.key)
                    if not policy.feedback_probes or policy.feedback_probes == probes:
                        policy = replace(policy, capture_manifest=True, feedback_probes=probes)
                        feedback_probe = observation.feedback_probe

    def observe(event):
        observation.observe(event, feedback_probe=feedback_probe)
        if prior is not None and attached and prior_http is None and getattr(event, "http_observation", None) is not None:
            event = replace(event, http_observation=None)
        return prior(event) if prior is not None else None

    return {**options, "attempt_observer": observe, **({"attempt_context": policy} if attached else {})}


@dataclass(frozen=True)
class _CheckpointKey:
    workspace: str
    stream: str
    sequence: int
    category: str
    start_kind: str


class _OpenCheckpointBatch:
    """Coalesce live projections and separately commit ready Swarm final observations."""

    def __init__(self, journal: SessionJournal, limit: int):
        self.journal = journal
        self.limit = limit
        self.loop = asyncio.get_running_loop()
        self.pending: dict[_CheckpointKey, tuple[dict | None, int | None]] = {}
        self.lock = threading.Lock()
        self.task: asyncio.Task[None] | None = None
        self._swarm_final = journal.receipt_batch_writer(limit, timeout=_FINAL_CHECKPOINT_TIMEOUT)

    def publish(self, key: _CheckpointKey, result: dict | None, first_text_ns: int | None):
        with self.lock:
            previous, first_seen = self.pending.get(key, (None, None))
            self.pending[key] = (
                previous if result is None else result,
                first_text_ns if first_seen is None else first_seen,
            )
        if self.task is None:
            self.task = self.loop.create_task(self._flush())

    def finish(self, key: _CheckpointKey):
        with self.lock:
            self.pending.pop(key, None)

    async def commit_swarm_final(self, key: _CheckpointKey, result: dict | None, first_text_ns: int | None):
        serialized = _serialize_outcome(result) if result is not None else None

        def write(db):
            if result is not None:
                _write_outcome_in(
                    db, key.workspace, key.stream, key.sequence, result, category=key.category,
                    start_kind=key.start_kind, first_text_ns=first_text_ns, serialized=serialized,
                )
            elif first_text_ns is not None:
                _write_first_stream_text(db, key.workspace, key.stream, key.sequence, first_text_ns, key.category)

        try:
            await self._swarm_final(write)
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.debug("Final Swarm provider checkpoint unavailable (%s)", type(exc).__name__)

    async def _flush(self):
        try:
            while self.pending:
                await self.journal.run_write(self._write_open_batch)
        finally:
            self.task = None

    def _write_open_batch(self):
        with self.lock:
            keys = list(self.pending)[:self.limit]
            selected = [(key, *self.pending.pop(key)) for key in keys]
        if not selected:
            return
        try:
            with self.journal.write_receipts(timeout=_OPEN_CHECKPOINT_TIMEOUT, reuse_with_timeout=True) as db:
                for key, result, first_text_ns in selected:
                    db.execute("SAVEPOINT provider_checkpoint")
                    try:
                        if result is not None:
                            _write_outcome_in(
                                db, key.workspace, key.stream, key.sequence, result,
                                category=key.category, start_kind=key.start_kind, first_text_ns=first_text_ns,
                            )
                        elif first_text_ns is not None:
                            _write_first_stream_text(
                                db, key.workspace, key.stream, key.sequence, first_text_ns, key.category,
                            )
                    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
                        db.execute("ROLLBACK TO provider_checkpoint")
                        logger.debug("Open provider checkpoint unavailable (%s)", type(exc).__name__)
                    db.execute("RELEASE provider_checkpoint")
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.debug("Open provider checkpoint batch unavailable (%s)", type(exc).__name__)


@asynccontextmanager
async def batch_provider_checkpoints(journal: SessionJournal, limit: int):
    """Share publication of open checkpoints within the current coordinator."""
    batch = _OpenCheckpointBatch(journal, limit) if limit > 1 else None
    token = _checkpoint_batch.set(batch)
    try:
        yield
    finally:
        _checkpoint_batch.reset(token)
        if batch is not None and batch.task is not None:
            _, cancelled = await drain_write(batch.task)
            if cancelled:
                raise cancelled


@asynccontextmanager
async def record_provider_outcomes(
    writer, step, sequence, *, start_kind="attempt.started", on_stream_drain=None, prepared_counts=False,
    feedback_probe=None, certify_buffered_no_send=False,
):
    """Persist the latest boundary without making the provider callback wait for disk."""
    pending = task = first_text_ns = None
    deferred = transfer_timer = None
    transfer_due = 0.0
    loop = asyncio.get_running_loop()
    started_ns = monotonic_ns()
    activity = previous = None
    batch = _checkpoint_batch.get()
    key = None
    if batch is not None and batch.journal is writer.journal and batch.loop is loop:
        can_batch = (start_kind == "attempt.started" and writer.category != "workflow") or (
            writer.category == "council" and start_kind in {"seat.started", "seat.phase_started", "facilitator.started"}
        )
        if can_batch:
            key = _CheckpointKey(writer.workspace, writer.id, sequence, writer.category, start_kind)
    if start_kind == "attempt.started" and (factory := _activity.get()) is not None:
        previous = await asyncio.to_thread(_previous_prepared_request, writer, sequence)
        activity = factory(writer, step, sequence, started_ns)

    async def flush():
        nonlocal pending
        while pending is not None:
            (result, final), pending = pending, None
            if key is not None and final and writer.category == "swarm-turn":
                await batch.commit_swarm_final(key, result, first_text_ns)
                continue
            write = writer.journal.run_write if key is not None and final else asyncio.to_thread
            if result is not None:
                await write(_record, writer.journal, writer.workspace, writer.id, sequence, result,
                            category=writer.category, start_kind=start_kind, first_text_ns=first_text_ns)
            else:
                await write(_record_first_stream_text, writer.journal, writer.workspace, writer.id,
                            sequence, first_text_ns, category=writer.category,
                            timeout=_FINAL_CHECKPOINT_TIMEOUT if final else _OPEN_CHECKPOINT_TIMEOUT)

    def queue(result, *, final=False):
        nonlocal pending, task
        if key is not None:
            if not final:
                batch.publish(key, result, first_text_ns)
                return
            batch.finish(key)
        pending = result, final
        if task is None or task.done():
            task = asyncio.create_task(flush())

    def publish_deferred():
        nonlocal deferred, transfer_timer, transfer_due
        result, deferred, transfer_timer = deferred, None, None
        transfer_due = loop.time() + _TRANSFER_INTERVAL
        queue(result)

    def checkpoint(summary, *, final=False, progress=False):
        nonlocal deferred, transfer_timer, transfer_due
        if activity is not None and (not final or "failure" in summary):
            change = prepared_request_change(summary, previous)
            activity.observe({**summary, "context_change": change} if change is not None else summary)
        result = {"step": step, "attempt_sequence": sequence, **summary}
        if not final:
            result["capture_open"] = True
        now = loop.time()
        if progress and now < transfer_due:
            deferred = result
            if transfer_timer is None:
                transfer_timer = loop.call_at(transfer_due, publish_deferred)
            return
        if transfer_timer is not None:
            transfer_timer.cancel()
            deferred = transfer_timer = None
        if progress:
            transfer_due = now + _TRANSFER_INTERVAL
        queue(result, final=final)

    def first_text():
        nonlocal first_text_ns
        first_text_ns = monotonic_ns() - started_ns
        if activity is not None:
            activity.first_visible(first_text_ns)
        if pending is None:
            queue(None)

    observation = ProviderObservation(checkpoint, first_text=first_text if start_kind == "attempt.started" else None,
                                      on_stream_drain=on_stream_drain, prepared_counts=prepared_counts,
                                      started_ns=started_ns, feedback_probe=feedback_probe)
    token = _active.set(observation)
    failure = None
    certified_no_send = False
    live_wait = getattr(activity, "route_wait", None)

    def route_wait(instance, model, state):
        observation.observe_queue_wait(instance, model, state)
        if live_wait is not None:
            live_wait(instance, model, state)

    worker_request = (writer.id, sequence) if start_kind == "attempt.started" and writer.category == "swarm-turn" else None
    try:
        with observe_schedule_wait(route_wait), observe_swarm_budget_request(worker_request):
            yield observation
    except Exception as exc:
        if certify_buffered_no_send:
            from llmcore import exceptions

            # A transport diagnosis can describe the final exchange of a
            # multi-request operation. Require the adapter's own exception.
            certified_no_send = isinstance(exc, getattr(exceptions, "ProviderRequestNotSent", ()))
        try:
            failure = provider_failure_metadata(exc)
        except Exception as unavailable:
            logger.debug("Provider diagnosis unavailable (%s)", type(unavailable).__name__)
        raise
    finally:
        _active.reset(token)
        if transfer_timer is not None:
            transfer_timer.cancel()
            deferred = transfer_timer = None
        summary = observation.summary(include_transfers=True)
        if certified_no_send and summary and summary["observed_routes"] == 1:
            [route] = summary["routes"]
            if scope := buffered_no_send_scope(route):
                summary["routes"] = [{**route, "buffered_no_send": scope}]
        if failure is not None:
            summary = {**(summary or {"observed_routes": 0, "routes": []}), "failure": failure}
        if summary is not None:
            checkpoint(summary, final=True)
        elif first_text_ns is not None:
            queue(None, final=True)
        if activity is not None:
            activity.finish()
        if task is not None:
            if writer.category in {"council", "workflow"}:
                # Finish this write before cancellation releases the producer lease.
                _, cancelled = await drain_write(task)
                if cancelled:
                    raise cancelled
            else:
                await asyncio.shield(task)


def record_first_stream_text():
    """Observe the first nonblank assistant delta on the owning host request."""
    observation = _active.get()
    if observation is not None and (callback := observation.first_text) is not None:
        observation.first_text = None
        callback()


def _write_first_stream_text(db, workspace, turn_id, sequence, elapsed, category):
    db.execute("""
        CREATE TABLE IF NOT EXISTS provider_first_stream_text (
            stream TEXT NOT NULL, attempt_seq INTEGER NOT NULL, elapsed_ns INTEGER NOT NULL,
            PRIMARY KEY (stream, attempt_seq),
            FOREIGN KEY (stream, attempt_seq) REFERENCES events(stream, seq) ON DELETE CASCADE
        ) WITHOUT ROWID
    """)
    db.execute("""
        INSERT INTO provider_first_stream_text (stream, attempt_seq, elapsed_ns)
        SELECT s.id, a.seq, ? FROM streams s JOIN events a ON a.stream=s.id
        WHERE s.id=? AND s.workspace=? AND s.category=? AND a.seq=? AND a.kind='attempt.started'
        ON CONFLICT(stream, attempt_seq) DO NOTHING
    """, (elapsed, turn_id, workspace, category, sequence))


def _record_first_stream_text(journal, workspace, turn_id, sequence, elapsed, *, category,
                              timeout=_OPEN_CHECKPOINT_TIMEOUT):
    try:
        with journal.write_receipts(timeout=timeout, reuse_with_timeout=True) as db:
            _write_first_stream_text(db, workspace, turn_id, sequence, elapsed, category)
    except (OSError, sqlite3.Error, ValueError) as exc:
        logger.debug("First streamed text timing unavailable (%s)", type(exc).__name__)


def _has_first_stream_text(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='provider_first_stream_text'"
    ).fetchone() is not None


def read_first_stream_text_in(db, turn_id, sequences):
    if not sequences or not _has_first_stream_text(db):
        return {}
    return dict(db.execute("""
        SELECT attempt_seq, elapsed_ns FROM provider_first_stream_text
        WHERE stream=? AND attempt_seq IN (SELECT value FROM json_each(?))
        AND typeof(elapsed_ns)='integer' AND elapsed_ns>=0
    """, (turn_id, json.dumps(sequences))))


def _serialize_outcome(result):
    return json.dumps({
        **{key: value for key, value in result.items() if key not in ("failure", "routes")},
        "routes": [{key: value for key, value in route.items() if key not in _ATTACHED_FIELDS}
                   for route in result["routes"]],
    })


def _write_outcome_in(db, workspace, turn_id, sequence, result, *, category, start_kind, first_text_ns,
                      serialized=None):
    if serialized is None:
        serialized = _serialize_outcome(result)
    failure = result.get("failure")
    # A workflow can reuse its step start after an interrupted, unadmitted send.
    # The coordinator holds its workflow lease through observation publication.
    reusable = category == "workflow" and start_kind in {"step.started", "step.model_retry_authorized"}
    if first_text_ns is not None:
        _write_first_stream_text(db, workspace, turn_id, sequence, first_text_ns, category)
    db.execute("""
        CREATE TABLE IF NOT EXISTS coding_provider_outcomes (
            turn_id TEXT NOT NULL,
            attempt_seq INTEGER NOT NULL,
            result TEXT NOT NULL,
            PRIMARY KEY (turn_id, attempt_seq),
            FOREIGN KEY (turn_id, attempt_seq) REFERENCES events(stream, seq) ON DELETE CASCADE
        ) WITHOUT ROWID
    """)
    saved = db.execute("""
        INSERT INTO coding_provider_outcomes (turn_id, attempt_seq, result)
        SELECT s.id, a.seq, ? FROM streams s JOIN events a ON a.stream=s.id
        WHERE s.id=? AND s.workspace=? AND s.category=? AND a.seq=? AND a.kind=?
        ON CONFLICT(turn_id, attempt_seq) DO UPDATE SET result=excluded.result
        WHERE ? OR CASE WHEN json_valid(coding_provider_outcomes.result)
            THEN json_type(coding_provider_outcomes.result, '$.capture_open')='true' ELSE 0 END
    """, (serialized, turn_id, workspace, category, sequence, start_kind, reusable))
    if saved.rowcount:
        basis = sha256(serialized.encode()).hexdigest()
        columns = {row["name"] for row in db.execute("PRAGMA table_info(coding_provider_outcomes)")}
        for column, field in _ROUTE_ATTACHMENTS.items():
            values = [route.get(field) for route in result["routes"]]
            recorded = any(values)
            if column not in columns:
                if not recorded:
                    continue
                db.execute(f"ALTER TABLE coding_provider_outcomes ADD COLUMN {column} TEXT")
            evidence = json.dumps({"basis": basis, "routes": values}) if recorded else None
            db.execute(f"UPDATE coding_provider_outcomes SET {column}=? WHERE turn_id=? AND attempt_seq=?",
                       (evidence, turn_id, sequence))
    if saved.rowcount and (failure or (reusable and not result.get("capture_open"))):
        # Store diagnoses alongside the original route payload so previous builds can still read it.
        column = _has_outcome_column(db, "failure")
        if failure and not column:
            db.execute("ALTER TABLE coding_provider_outcomes ADD COLUMN failure TEXT")
        if column or failure:
            db.execute("UPDATE coding_provider_outcomes SET failure=? WHERE turn_id=? AND attempt_seq=?",
                       (json.dumps(failure) if failure else None, turn_id, sequence))


def _record(journal, workspace, turn_id, sequence, result, *, category="coding", start_kind="attempt.started",
            first_text_ns=None):
    serialized = _serialize_outcome(result)
    try:
        timeout = _OPEN_CHECKPOINT_TIMEOUT if result.get("capture_open") else _FINAL_CHECKPOINT_TIMEOUT
        with journal.write_receipts(timeout=timeout, reuse_with_timeout=True) as db:
            _write_outcome_in(
                db, workspace, turn_id, sequence, result, category=category, start_kind=start_kind,
                first_text_ns=first_text_ns, serialized=serialized,
            )
    except (OSError, sqlite3.Error, ValueError) as exc:
        logger.debug("Recorded provider outcome unavailable (%s)", type(exc).__name__)


def _has_outcome_column(db, name):
    return db.execute("SELECT 1 FROM pragma_table_info('coding_provider_outcomes') WHERE name=?", (name,)).fetchone()


def _has_outcomes(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_provider_outcomes'",
    ).fetchone() is not None


def provider_outcomes_in(db, turn_id, *, attempt_sequence, step):
    if not _has_outcomes(db):
        return None
    row = db.execute("SELECT * FROM coding_provider_outcomes WHERE turn_id=? AND attempt_seq=?",
                     (turn_id, attempt_sequence)).fetchone()
    if row is None:
        return None
    return _read_outcome(row, attempt_sequence, step)


def read_timeout_resend_route(turn, provider, model):
    """Make an implicit route explicit from the original request's observation."""
    if provider and model:
        return {"provider": provider, "model": model}
    if not (attempt := turn.recoverable_provider_attempt):
        return None
    with turn.journal.transaction() as db:
        outcome = provider_outcomes_in(db, turn.id, attempt_sequence=attempt["sequence"], step=attempt["step"])
    if not outcome or outcome["observed_routes"] != 1 or len(outcome["routes"]) != 1:
        return None
    original = outcome["routes"][0]
    if (provider and original["instance"] != provider) or (model and original["model"] != model):
        return None
    return {"provider": original["instance"], "model": original["model"]}


def previous_prepared_request_in(db, turn_id, sequence):
    """Select the immediate predecessor, even if it has no provider evidence."""
    previous = db.execute("""
        SELECT seq,json_extract(body,'$.step') AS step FROM events
        WHERE stream=? AND seq<? AND kind='attempt.started' ORDER BY seq DESC LIMIT 1
    """, (turn_id, sequence)).fetchone()
    if previous is not None:
        return previous["seq"], provider_outcomes_in(db, turn_id, attempt_sequence=previous["seq"], step=previous["step"])
    return None


def _previous_prepared_request(writer, sequence):
    try:
        with writer.journal.transaction() as db:
            db.execute("BEGIN")
            return previous_prepared_request_in(db, writer.id, sequence)
    except (OSError, ValueError, sqlite3.Error):
        logger.debug("Previous recorded request evidence unavailable")
        return None


def prepared_request_change(summary, previous):
    current = summary["routes"][-1] if summary and summary["routes"] else {}
    if previous is None or not (counts := current.get("prepared_context")):
        return None
    sequence, observed = previous
    older = observed["routes"][-1] if observed and observed["routes"] else {}
    change = {"from_request": sequence, "state": "unavailable"}
    if not (before := older.get("prepared_context")):
        return change
    if (current["instance"], current["model"]) != (older["instance"], older["model"]):
        return {**change, "state": "route_changed"}
    delta = {key: counts[key] - before[key] for key in _PREPARED_LABELS if key in counts and key in before}
    if delta:
        change.update(state="compared", count_delta=delta)
        old_sources, new_sources = (
            route.get("context_packing", {}).get("preparation", {}).get("source_counts") for route in (older, current)
        )
        if old_sources is not None and new_sources is not None:
            change["source_count_delta"] = preparation_source_delta(old_sources, new_sources)
    return change


def provider_outcomes_for_turn_in(db, turn_id, *, council=False, after_attempt=0):
    if not _has_outcomes(db):
        return {}
    kinds = ("seat.started", "seat.phase_started", "facilitator.started") if council else ("attempt.started", None, None)
    return {
        row["attempt_seq"]: result
        for row in db.execute("""
            SELECT o.*,
                   CASE a.kind WHEN 'seat.started' THEN json_extract(a.body,'$.round') - 1
                               WHEN 'seat.phase_started' THEN json_extract(a.body,'$.round') - 1
                               WHEN 'facilitator.started' THEN json_extract(a.body,'$.for_round') - 1
                               ELSE json_extract(a.body,'$.step') END AS step
            FROM coding_provider_outcomes o JOIN events a ON a.stream=o.turn_id AND a.seq=o.attempt_seq
            WHERE o.turn_id=? AND o.attempt_seq>? AND a.kind IN (?,?,?)
        """, (turn_id, after_attempt, *kinds))
        if (result := _read_outcome(row, row["attempt_seq"], row["step"])) is not None
    }


def _read_outcome(row, attempt_sequence, step):
    columns = row.keys()
    raw = row["result"]
    result = _decode_outcome(raw, attempt_sequence, step, row["failure"] if "failure" in columns else None)
    if result is not None:
        if "wire_transfers" in columns:
            for route, values in _evidence_items(result, raw, row["wire_transfers"]):
                if valid_wire_transfers(values, route.get("http")):
                    route["http_transfers"] = values
        if "dispatch_timing" in columns:
            for route, values in _evidence_items(result, raw, row["dispatch_timing"]):
                if _valid_dispatch_timing(values, route.get("phases")):
                    route["dispatch_timing"] = values
        if "budget_admission" in columns:
            for route, values in _evidence_items(result, raw, row["budget_admission"]):
                if _valid_budget_admission(values, route.get("phases")):
                    route["budget_admission"] = values
        if "context_packing" in columns:
            for route, values in _evidence_items(result, raw, row["context_packing"]):
                if _valid_route_packing(values, route):
                    route["context_packing"] = values
        if "stream_activity" in columns:
            for route, values in _evidence_items(result, raw, row["stream_activity"]):
                if _valid_stream_activity(values):
                    route["stream_activity"] = values
        if "client_timing" in columns:
            for route, values in _evidence_items(result, raw, row["client_timing"]):
                if _valid_client_timing(values, route):
                    route["client_timing"] = values
        if "stream_drain" in columns:
            for route, values in _evidence_items(result, raw, row["stream_drain"]):
                if _valid_stream_drain(values, route):
                    route["stream_drain"] = values
        if "native_input" in columns:
            for route, values in _evidence_items(result, raw, row["native_input"]):
                if valid_native_input(values):
                    route["native_input"] = values
        if "numbered_feedback" in columns:
            for route, values in _evidence_items(result, raw, row["numbered_feedback"]):
                if _valid_numbered_feedback(values, route):
                    route["numbered_feedback"] = values
        if "route_transport_failures" in columns:
            for route, values in _evidence_items(result, raw, row["route_transport_failures"]):
                if valid_route_transport_failure(values, route["outcome"], route.get("status_code")):
                    route["transport_failure"] = values
        if "route_connection_scopes" in columns:
            for route, value in _evidence_items(result, raw, row["route_connection_scopes"]):
                if valid_route_connection_scope(value, route):
                    route[CONNECTION_SCOPE_FIELD] = value
        if "buffered_no_send_scopes" in columns:
            for route, scope in _evidence_items(result, raw, row["buffered_no_send_scopes"]):
                if scope in ("connect", "pool") and scope == buffered_no_send_scope(route):
                    route["buffered_no_send"] = scope
    return result


def _evidence_items(result, raw, evidence):
    if not isinstance(raw, str) or not isinstance(evidence, str) or len(evidence) > 32_768:
        return
    try:
        payload = json.loads(evidence)
    except (ValueError, RecursionError):
        return
    if (not isinstance(payload, dict) or payload.get("basis") != sha256(raw.encode()).hexdigest()
            or not isinstance(values := payload.get("routes"), list) or len(values) != len(result["routes"])):
        return
    yield from zip(result["routes"], values, strict=True)


def _decode_outcome(raw, attempt_sequence, step, raw_failure=None):
    try:
        result = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if isinstance(result, dict):
        if result.get("capture_open") is True:
            result.pop("capture_open")
        elif raw_failure is not None:
            try:
                failure = json.loads(raw_failure)
            except (TypeError, ValueError):
                failure = None
            if valid_provider_failure(failure):
                result["failure"] = failure
    return result if valid_provider_outcome(result, attempt_sequence=attempt_sequence, step=step) else None


def conversation_provider_attempts(journal, workspace, parent, *, instance=None, limit, include_first_text=False,
                                   session_id=None):
    """Read recent observed routes in reverse conversation append order."""
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Invalid provider attempt history limit")
    attempts = []
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if not _has_outcomes(db):
                return attempts
            positions, scope = conversation_positions(db, workspace, parent)
            timing_column, timing_join = "NULL", ""
            if include_first_text and _has_first_stream_text(db):
                timing_column = """
                    CASE WHEN json_extract(CASE WHEN json_valid(o.result) THEN o.result ELSE '{}' END,
                                           '$.capture_open') IS NOT 1 THEN t.elapsed_ns END
                """
                timing_join = """
                    LEFT JOIN provider_first_stream_text t ON t.stream=p.stream AND t.attempt_seq=p.seq
                        AND typeof(t.elapsed_ns)='integer' AND t.elapsed_ns>=0
                """
            rows = db.execute(f"""
                SELECT p.stream, p.seq, a.at, json_extract(a.body,'$.step') AS step, o.*,
                       {timing_column} AS first_stream_text_ns
                FROM ({positions}) p JOIN coding_provider_outcomes o ON o.turn_id=p.stream AND o.attempt_seq=p.seq
                JOIN events a ON a.stream=p.stream AND a.seq=p.seq AND a.kind='attempt.started'
                JOIN events opening ON opening.stream=p.stream AND opening.seq=1
                {timing_join}
                WHERE json_array_length(CASE WHEN json_valid(o.result) THEN o.result ELSE '{{}}' END, '$.routes') > 0
                AND (? IS NULL OR json_extract(opening.body,'$.llmcore_session_id')=?)
                AND (? IS NULL OR EXISTS (
                    SELECT 1 FROM json_each(CASE WHEN json_valid(o.result) THEN o.result ELSE '{{}}' END, '$.routes') r
                    WHERE json_extract(CASE WHEN r.type='object' THEN r.value ELSE '{{}}' END, '$.instance')=?
                ))
                ORDER BY p.position DESC LIMIT ?
            """, (*scope, session_id, session_id, instance, instance, limit))
            for row in rows:
                result = _read_outcome(row, row["seq"], row["step"])
                if result is None:
                    continue
                omitted = result["observed_routes"] - len(result["routes"])
                for route in reversed(result["routes"]):
                    if instance is None or instance == route["instance"]:
                        # First text is a host request timing. A fallback can make its producing route ambiguous.
                        first_text = (row["first_stream_text_ns"]
                                      if result["observed_routes"] == 1 and route["outcome"] == "returned" else None)
                        attempts.append(RecordedProviderAttempt(
                            row["stream"], row["seq"], row["step"], row["at"], route, omitted, first_text,
                        ))
                        if len(attempts) == limit:
                            return attempts
    except (FileNotFoundError, UninitializedJournal):
        pass
    return attempts


def parse_turn_attempt_options(terms, *, default_turn=None, usage_command=False):
    fields = {"--limit": "limit", "--before": "before"}
    if usage_command:
        usage = "Use /usage {last|turn TURN_ID} --attempts [--before RECEIPT] [--limit N]."
    else:
        usage = "Use /status attempts [--turn TURN_ID] [--before RECEIPT] [--limit N]."
        fields["--turn"] = "turn_id"
    options = {}
    if len(terms) % 2:
        raise ValueError(usage)
    for flag, value in zip(terms[::2], terms[1::2], strict=True):
        key = fields.get(flag)
        if key is None or key in options:
            raise ValueError(usage)
        if key == "turn_id":
            try:
                options[key] = UUID(value).hex
            except ValueError:
                raise ValueError("Enter a recorded turn ID after --turn") from None
        elif len(value) <= (2 if key == "limit" else 19) and value.isascii() and value.isdecimal():
            options[key] = int(value)
        else:
            raise ValueError(usage)
    options.setdefault("turn_id", default_turn)
    if ((options["turn_id"] is None and not usage_command)
            or not 1 <= options.get("limit", 12) <= 50 or options.get("before", 1) < 1):
        raise ValueError(usage)
    return options


def trim_provider_timing(route, *, include_phases, include_client_timing, include_stream_drain=True,
                         include_budget_admission=True):
    if not include_phases:
        for key in ("phases", "dispatch_timing", "context_packing"):
            route.pop(key, None)
    if not include_phases or not include_client_timing:
        route.pop("client_timing", None)
    if not include_phases or not include_stream_drain:
        route.pop("stream_drain", None)
    if not include_phases or not include_budget_admission:
        route.pop("budget_admission", None)


def read_turn_attempts(journal, workspace, turn_id, *, parent=None, limit=12, before=None,
                       include_timing=True, include_usage=False, include_phases=True, include_context_change=True,
                       include_headless=False, include_client_timing=True, include_stream_drain=True,
                       include_budget_admission=True):
    """Read request boundaries and optional transport evidence from the same journal snapshot."""
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_recovery import turn_recovery_in
    from wairu.sessions.turn_usage import add_request_usage, model_request_records

    turn_id = UUID(turn_id).hex if turn_id is not None else None
    if turn_id is None and parent is None:
        raise ValueError("Select a recorded conversation or enter a turn ID")
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Use an attempt history limit between 1 and 50")
    if before is not None and (type(before) is not int or before < 1):
        raise ValueError("Use a positive request receipt for --before")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            stream = coding_turn(db, workspace, parent, turn_id, include_headless=include_headless)
            if stream is None:
                if include_headless:
                    raise ValueError("Unknown recorded turn in this conversation or the workspace's headless journal")
                if parent is not None:
                    raise ValueError("Unknown recorded turn in this conversation")
                raise ValueError("Unknown recorded turn in this workspace")
            turn = CodingReceipts(journal, workspace, stream["id"], parent=stream["parent"])
            turn.load_in(db)
            if before is not None and before > turn.tail:
                raise ValueError("The request cursor is ahead of the turn journal")
            snapshot = turn_recovery_in(db, turn, live=turn.claimed(), include_spending=False)
            records = model_request_records(db, turn, snapshot, include_timing=include_timing)
            if include_usage:
                from wairu.sessions.turn_usage import _first_tool_proposal_timing

                # Bind accepted proposals before slicing so an off-screen first
                # group still anchors the turn's first-tool timing summary.
                _, tool_proposals = _first_tool_proposal_timing(turn, records, {})
                for row in records:
                    if proposal := tool_proposals.get(row["request_sequence"]):
                        row["tool_proposal"] = proposal
            if include_usage:
                from wairu.sessions.turn_usage import idle_retry_links

                # Link before slicing so a pending or off-screen counterpart
                # still binds to the same verified idle authorization.
                idle_retry_links(db, turn, records)
            page = [row for row in reversed(records)
                    if before is None or row["request_sequence"] < before][:limit + 1]
            page, more = page[:limit], len(page) > limit
            if include_usage:
                add_request_usage(db, turn, page)
                timings = read_first_stream_text_in(db, turn.id, [row["request_sequence"] for row in page])
                for row in page:
                    row["first_stream_text_ns"] = timings.get(row["request_sequence"])
            for row in page:
                if outcome := provider_outcomes_in(db, turn.id, attempt_sequence=row["request_sequence"], step=row["step"]):
                    if include_context_change:
                        prior = previous_prepared_request_in(db, turn.id, row["request_sequence"])
                        if change := prepared_request_change(outcome, prior):
                            row["context_change"] = change
                    for route in outcome["routes"]:
                        trim_provider_timing(route, include_phases=include_phases, include_client_timing=include_client_timing,
                                             include_stream_drain=include_stream_drain,
                                             include_budget_admission=include_budget_admission)
                    row["provider_outcome"] = outcome
            return {
                "schema": TURN_ATTEMPTS_SCHEMA, "turn_id": turn.id, "through_seq": turn.tail,
                "requests": page, "next_before": page[-1]["request_sequence"] if more else None,
            }
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("Unknown recorded turn in this workspace") from None


def valid_turn_attempts(report, turn_id, *, before, limit):
    from wairu.sessions.turn_usage import MODEL_REQUEST_STATES

    tail, rows, next_before = report.get("through_seq"), report.get("requests"), report.get("next_before")
    if (report.keys() != {"schema", "turn_id", "through_seq", "requests", "next_before"}
            or report["schema"] != TURN_ATTEMPTS_SCHEMA or report["turn_id"] != turn_id
            or type(tail) is not int or tail < 1 or not isinstance(rows, list) or len(rows) > limit
            or (before is not None and before > tail)):
        return False
    previous = tail + 1 if before is None else before
    for row in rows:
        required = {"request_sequence", "step", "state", "started_at"}
        if (not isinstance(row, dict) or not required <= row.keys() <= required | {
                "boundary", "boundary_sequence", "provider_outcome", "receipt_elapsed_us", "truncated_tool_stream",
                "context_change"}):
            return False
        sequence, step, state = row["request_sequence"], row["step"], row["state"]
        if (type(sequence) is not int or not 1 < sequence < previous or type(step) is not int or step < 0
                or not isinstance(state, str) or state not in MODEL_REQUEST_STATES
                or not isinstance(row["started_at"], str)):
            return False
        boundary = row.get("boundary_sequence")
        if "boundary_sequence" in row and (type(boundary) is not int or not sequence < boundary <= tail):
            return False
        if "receipt_elapsed_us" in row:
            elapsed = row["receipt_elapsed_us"]
            if boundary is None or type(elapsed) is not int or not 0 <= elapsed < 2**63:
                return False
        if "truncated_tool_stream" in row and (row["truncated_tool_stream"] is not True or state != "settled"):
            return False
        if "provider_outcome" in row and not valid_provider_outcome(row["provider_outcome"], attempt_sequence=sequence, step=step):
            return False
        if "context_change" in row and not _valid_prepared_change(row["context_change"], sequence):
            return False
        previous = sequence
    return next_before is None or (type(next_before) is int and len(rows) == limit and next_before == previous)


def turn_attempt_rows(report):
    from wairu.sessions.spending import format_usd

    rows = [("Recorded turn", f"{report['turn_id']} · journal #{report['through_seq']}")]
    if not report["requests"]:
        rows.append(("Model requests", "No requests in this page"))
    for request in report["requests"]:
        label = f"Step {request['step'] + 1} · request #{request['request_sequence']}"
        state = request["state"]
        if boundary := request.get("boundary_sequence"):
            state += f" · receipt #{boundary}"
        if "receipt_elapsed_us" in request:
            state += f" · {format_elapsed_us(request['receipt_elapsed_us'])} to receipt"
        rows.append((label, state))
        accounting_index = len(rows)
        if proposal := request.get("tool_proposal"):
            detail = f"step {proposal['step'] + 1} · {proposal['call_count']} calls · receipt #{proposal['proposal_sequence']}"
            if proposal["recovered"]:
                detail += " · reconciled after downtime · request timing unavailable"
            elif (elapsed := proposal["request_elapsed_us"]) is None:
                detail += " · request timing unavailable"
            else:
                detail += f" · {format_elapsed_us(elapsed)} to proposal"
            rows.append(("Accepted tool proposal", detail))
        if link := request.get("idle_retry"):
            detail = (f"authorized at #{link['authorization_sequence']} · stream idle · "
                      f"original request #{link['original_attempt_sequence']} · additional charge possible")
            if retry_at := link.get("retry_attempt_sequence"):
                detail += f" · retry request #{retry_at}"
            rows.append(("Idle retry", detail))
        if request.get("truncated_tool_stream"):
            rows.append(("Output limit", "Provider cut off the tool proposal before execution"))
        if outcome := request.get("provider_outcome"):
            if failure := outcome.get("failure"):
                rows.append(("Provider diagnosis", format_provider_failure(failure)))
            if outcome["observed_routes"] > len(outcome["routes"]):
                rows.append(("Retention", f"Showing the latest {len(outcome['routes'])} of {outcome['observed_routes']} routes"))
            for route, label in _observed_route_labels(outcome, transport=True):
                rows.append(("Provider route", label))
                if route.get("phases"):
                    rows.append(("Provider phases", _format_route_phases(route)))
                if timing := format_dispatch_timing(route.get("dispatch_timing")):
                    rows.append(("Dispatch timing", " · ".join(timing)))
                if budget := format_budget_admission(route.get("budget_admission")):
                    rows.append(("Budget admission", budget))
                if timing := format_client_timing(route):
                    rows.append(("Observed client timing", " · ".join(timing)))
                if estimate := format_native_input(route.get("native_input")):
                    rows.append(("Prepared wire input", estimate))
                if packing := route.get("context_packing"):
                    rows.extend(context_packing_rows(packing))
                if activity := _format_route_stream_activity(route):
                    rows.append(("Stream activity", activity))
        if not outcome or not outcome["routes"]:
            rows.append(("Provider route", "No saved transport observation"))
        if change := format_prepared_change(request.get("context_change")):
            rows.append(("Prepared input change", change))
        if "first_stream_text_ns" in request:
            first_text = request["first_stream_text_ns"]
            rows.append(("First streamed text",
                         f"{format_elapsed_us(first_text // 1_000)} from dispatch" if first_text is not None else "Unavailable"))
        if "usage" in request:
            usage = request["usage"]
            if usage is None:
                accounting = [("Model usage", "Unavailable")]
            else:
                fields = usage["fields"]
                counts = [f"{fields[key]:,}" if key in fields else "unknown"
                          for key in ("prompt_tokens", "completion_tokens")]
                details = f"{counts[0]} in / {counts[1]} out · {usage['source']}"
                instance = fields.get("configured_instance") or fields.get("provider")
                if model := fields.get("model"):
                    details += f" · {instance}:{model}" if instance else f" · {model}"
                accounting = [("Model usage", details)]
                if upstream := fields.get("upstream_provider"):
                    rows.append(("Serving provider", upstream))
                if usage["source"] == "provider-reported" and (pair := compare_input_tokens(outcome, fields)):
                    rows.append(("Input token comparison", format_input_comparison(pair)))
                for key, label in (("cached_tokens", "Cache read"), ("cache_write_tokens", "Cache write"),
                                   ("reasoning_tokens", "Reasoning")):
                    if key in fields:
                        rows.append((label, f"{fields[key]:,} tokens"))
                if "reported_cost_usd" in fields:
                    fee = fields["reported_cost_usd"]
                    rows.append(("Reported fee", f"${fee or 0} USD"))
            if "budget_settled_nano_usd" in request:
                accounting.append(("Budget settlement", format_usd(request["budget_settled_nano_usd"]) + " USD"))
            rows[accounting_index:accounting_index] = accounting
    if cursor := report["next_before"]:
        rows.append(("Older requests", f"--before {cursor}"))
    return rows


def provider_summary(result):
    """Remove coding request coordinates for other receipt timelines."""
    return {key: result[key] for key in ("observed_routes", "routes", "failure") if key in result}


def provider_activity_in(db, turn_id, *, attempt_sequence, step):
    observed = provider_outcomes_in(db, turn_id, attempt_sequence=attempt_sequence, step=step)
    if observed is None:
        return {}
    fields = provider_activity_fields(observed)
    if "prepared_context" in fields:
        previous = previous_prepared_request_in(db, turn_id, attempt_sequence)
        if change := prepared_request_change(observed, previous):
            fields["context_change"] = change
    return fields


def provider_activity_fields(summary):
    """Project the latest validated route as metadata for a running monitor."""
    failure = summary.get("failure")
    fields = {"failure": failure} if valid_provider_failure(failure) else {}
    if not (routes := summary["routes"]):
        return fields
    route = routes[-1]
    fields.update(observed_routes=summary["observed_routes"], provider_outcome=route["outcome"],
                  instance=route["instance"], model=route["model"])
    if phases := route.get("phases"):
        fields["provider_phase"] = phases[-1]["phase"]
    if timing := route.get("dispatch_timing"):
        fields["dispatch_timing"] = timing
    if budget := route.get("budget_admission"):
        fields["budget_admission"] = budget
    if timing := route.get("client_timing"):
        fields["client_timing"] = timing
    if context := route.get("prepared_context"):
        fields["prepared_context"] = context
    if native_input := route.get("native_input"):
        fields["native_input"] = native_input
    if packing := route.get("context_packing"):
        fields["context_packing"] = packing
    if change := summary.get("context_change"):
        fields["context_change"] = change
    if activity := route.get("stream_activity"):
        fields["stream_activity"] = activity
    if drain := route.get("stream_drain"):
        fields["stream_drain"] = drain
    if http := route.get("http"):
        fields["http_state"] = http["state"]
        if exchanges := http["exchanges"]:
            latest = exchanges[-1]
            fields.update(exchange=latest["exchange"], http_outcome=latest["outcome"])
            if transfer := next((item for item in reversed(route.get("http_transfers", ()))
                                 if item["exchange"] == latest["exchange"]), None):
                fields["http_transfer"] = transfer
            if "status_code" in latest:
                fields["status_code"] = latest["status_code"]
    if route.get("status_source") == "stream":
        fields["stream_error_code"] = route["status_code"]
    elif "status_code" not in fields and "status_code" in route:
        fields["status_code"] = route["status_code"]
    return fields


def format_prepared_context(context):
    return [f"{context[key]:,} {label}" for key, label in _PREPARED_LABELS.items() if key in context]


def format_native_input(estimate):
    if estimate:
        return (f"{estimate['input_bytes']:,} B · {estimate['input_tokens']:,} tokens by character estimate"
                f" · exchange {estimate['exchange']}")
    return None


def compare_input_tokens(outcome, usage):
    """Compare provider-reported input with its successful native exchange."""
    routes = outcome.get("routes") if outcome else None
    if not routes or not usage:
        return None
    route = routes[-1]
    identity = usage.get("configured_instance") or usage.get("provider")
    native = route.get("native_input")
    wire = route.get("http", {})
    if (route["outcome"] != "returned" or (route["instance"], route["model"]) != (identity, usage.get("model"))
            or not valid_native_input(native) or wire.get("state") != "observed"
            or wire["missing"] or wire["limited"]):
        return None
    successful = [row for row in wire["exchanges"] if 200 <= row.get("status_code", 0) < 300]
    if len(successful) != 1 or successful[0] != wire["exchanges"][-1]:
        return None
    exchange = successful[0]
    reported = usage.get("prompt_tokens")
    if (exchange["outcome"] not in {"eof", "closed"} or exchange["exchange"] != native["exchange"]
            or type(reported) is not int or reported < 0):
        return None
    return {"exchange": native["exchange"], "input_bytes": native["input_bytes"],
            "estimated_input_tokens": native["input_tokens"], "reported_input_tokens": reported}


def format_input_comparison(pair):
    reported, estimated = pair["reported_input_tokens"], pair["estimated_input_tokens"]
    label = f"{reported:,} provider-reported / {estimated:,} by character estimate"
    if estimated:
        label += f" ({reported / estimated:.2f}×)"
    if "paired_requests" in pair:
        label += f" · {pair['paired_requests']:,} paired requests"
    return label


def _valid_prepared_change(change, sequence):
    required = {"from_request", "state"}
    if (not isinstance(change, dict) or not required <= change.keys()
            or type(change["from_request"]) is not int or not 1 < change["from_request"] < sequence):
        return False
    state = change["state"]
    if state in ("unavailable", "route_changed"):
        return change.keys() == required
    if (state != "compared" or not required | {"count_delta"} <= change.keys() <=
            required | {"count_delta", "source_count_delta"}):
        return False
    counts, sources = change["count_delta"], change.get("source_count_delta", {})
    return (isinstance(counts, dict) and bool(counts) and counts.keys() <= _PREPARED_LABELS.keys()
            and isinstance(sources, dict) and sources.keys() <= _SOURCE_LABELS.keys()
            and all(type(value) is int and abs(value) < 2**63 for value in (*counts.values(), *sources.values())))


def format_prepared_change(change):
    if not change:
        return None
    prefix = f"vs request #{change['from_request']}"
    if change["state"] == "unavailable":
        return f"{prefix} · previous input comparison unavailable"
    if change["state"] == "route_changed":
        return f"{prefix} · different model route"
    deltas = [f"{value:+,} {_PREPARED_LABELS[key]}" for key, value in change["count_delta"].items() if value]
    deltas.extend(f"{value:+,} {_SOURCE_LABELS[key]}" for key, value in change.get("source_count_delta", {}).items() if value)
    return " · ".join((prefix, *(deltas or ["no measured count change"])))


def format_provider_phase(phase):
    return _PHASE_LABELS[phase]


def format_budget_admission(budget):
    if budget:
        return f"{budget['state']} · {format_elapsed_us(budget['elapsed_ns'] // 1_000)}"
    return None


def format_dispatch_timing(timing):
    if not timing:
        return []
    parts = [f"dispatch to route {format_elapsed_us(timing['resolved_ns'] // 1_000)}"]
    if "adapter_entered_ns" in timing:
        parts.append(f"dispatch to adapter {format_elapsed_us(timing['adapter_entered_ns'] // 1_000)}")
    return parts


def format_client_timing(route):
    timing = route.get("client_timing", {})
    parts = []
    if wait := timing.get("queue_wait"):
        if wait["state"] == "queued":
            parts.append("route wait observed without a closing boundary")
        else:
            elapsed = wait["end_ns"] - wait["queued_ns"]
            label = "route slot granted" if wait["state"] == "admitted" else "wait ended before grant"
            parts.append(f"{label} after {format_elapsed_us(elapsed // 1_000)}")
    if payload := timing.get("first_payload"):
        elapsed = payload["at_ns"] - route["dispatch_timing"]["adapter_entered_ns"]
        kinds = ", ".join(kind.replace("_", " ") for kind in payload["kinds"])
        parts.append(f"first model payload ({kinds}) {format_elapsed_us(elapsed // 1_000)} after adapter entry")
    if (drain := route.get("stream_drain")) and (dispatch := route.get("dispatch_timing")):
        elapsed = drain["at_ns"] - dispatch["adapter_entered_ns"]
        parts.append(f"provider stream drained {format_elapsed_us(elapsed // 1_000)} after adapter entry")
        if "finish_ns" in drain:
            elapsed = drain["finish_ns"] - drain["at_ns"]
            parts.append(f"route observation ended {format_elapsed_us(elapsed // 1_000)} after drain")
    return parts


def format_stream_activity(activity):
    if not activity:
        return []
    return [f"{activity['chunks']:,} chunks", *(
        f"{activity[key]:,} {label}" for key, label in (
            ("reasoning_chunks", "reasoning"), ("text_chunks", "text"),
            ("tool_call_chunks", "tool fragments"), ("usage_chunks", "usage"),
        ) if activity[key]
    )]


def live_model_activity(fields, *, visible_text=False):
    """Describe the latest observed output separately from the request lifecycle."""
    if fields.get("stream_drain"):
        return "settling_reply"
    payload = (fields.get("stream_activity") or {}).get("latest_payload")
    if payload in ("reasoning", "tool_call", "text", "usage"):
        return payload
    if visible_text:
        return "text"
    status = fields.get("status_code", 0)
    if fields.get("provider_phase") in ("stream_opened", "stream_consumed") or 200 <= status < 300:
        return "awaiting_payload"
    return "waiting"


def _format_route_stream_activity(route):
    activity = route.get("stream_activity")
    if activity:
        parts = format_stream_activity(activity)
        if (route["outcome"] != "returned" and activity["reasoning_chunks"]
                and not (activity["text_chunks"] or activity["tool_call_chunks"])):
            parts.append("no answer text or tool fragments observed")
        return " · ".join(parts)
    exchanges = route.get("http", {}).get("exchanges", ())
    if (exchanges and exchanges[-1]["outcome"] in {"failed", "cancelled"}
            and 200 <= exchanges[-1].get("status_code", 0) < 300
            and any(phase["phase"] == "stream_consumed" for phase in route.get("phases", ()))):
        return "HTTP response received · no stream chunks observed"
    return ""


def valid_provider_outcome(result, *, attempt_sequence, step):
    required = {"step", "attempt_sequence", "observed_routes", "routes"}
    return (
        isinstance(result, dict) and required <= result.keys() <= required | {"failure"}
        and type(result["step"]) is int and 0 <= result["step"] == step
        and type(result["attempt_sequence"]) is int and result["attempt_sequence"] == attempt_sequence
        and valid_provider_summary(provider_summary(result))
    )


def valid_provider_summary(result):
    required = {"observed_routes", "routes"}
    return (
        isinstance(result, dict) and required <= result.keys() <= required | {"failure"}
        and ("failure" not in result or valid_provider_failure(result["failure"]))
        and isinstance(routes := result["routes"], list) and len(routes) <= _LIMIT
        and (bool(routes) or "failure" in result)
        and type(count := result["observed_routes"]) is int and len(routes) <= count < 2**63
        and min(count, _LIMIT) == len(routes) and all(map(_valid_route, routes))
    )


def format_route_outcome(route, *, transport=False, request_failure=None):
    parts = [f"{route['instance']}:{route['model']}", _OUTCOMES[route["outcome"]]]
    if status := format_provider_status(route):
        parts.append(status)
    scope = route.get(CONNECTION_SCOPE_FIELD)
    if (failure := route.get("transport_failure")) and (scope or request_failure != route_transport_diagnosis(route)):
        parts.append(format_route_transport_failure(failure, connection_scope=scope))
    if "duration_ns" in route:
        parts.append(f"{route['duration_ns'] / 1_000_000_000:.2f}s")
    if route["outcome"] == "unconfirmed" and (phases := route.get("phases")):
        latest = phases[-1]["phase"]
        if latest != "finished":
            parts.append(f"last observed {format_provider_phase(latest)}")
    if transport and "http" in route:
        parts.append(format_wire(route["http"], transfers=route.get("http_transfers", ())))
    return " · ".join(parts)


def _observed_route_labels(observed, *, transport=False):
    routes = observed["routes"]
    for index, route in enumerate(routes, 1):
        # The request diagnosis can explain the terminal route. Earlier routes
        # retain their own outcomes, including repeated failures during retries.
        request_failure = observed.get("failure") if index == len(routes) else None
        yield route, format_route_outcome(route, transport=transport, request_failure=request_failure)


def _format_route_phases(route):
    return " → ".join(
        f"{_PHASE_LABELS[row['phase']]} +{format_elapsed_us(row['elapsed_ns'] // 1_000)}" for row in route["phases"]
    )


def provider_outcome_lines(observed):
    count = observed["observed_routes"]
    routes = observed["routes"]
    if failure := observed.get("failure"):
        yield f"Provider diagnosis · {format_provider_failure(failure)}"
    if count > len(routes):
        yield f"Showing the latest {len(routes)} of {count} observed routes."
    for route, label in _observed_route_labels(observed):
        yield f"Provider observation · request #{observed['attempt_sequence']} · {label}"
        if route.get("phases"):
            yield f"Provider phases · {_format_route_phases(route)}"
        if timing := format_client_timing(route):
            yield "Observed client timing · " + " · ".join(timing)
        if estimate := format_native_input(route.get("native_input")):
            yield f"Prepared wire input · {estimate}"
        if "http" in route:
            yield format_wire(route["http"], transfers=route.get("http_transfers", ()))
        if activity := _format_route_stream_activity(route):
            yield f"Stream activity · {activity}"


def provider_diagnostic_lines(summary, *, dispatch_refused=False):
    if not valid_provider_summary(summary):
        return
    routes, total = summary["routes"], summary["observed_routes"]
    if total > len(routes):
        yield f"Showing the latest {len(routes)} of {total} observed routes."
    for route, label in _observed_route_labels(summary):
        yield f"{route['instance']}:{route['model']} · scheduling denied" if dispatch_refused else label
        if route.get("phases"):
            yield f"  Provider phases · {_format_route_phases(route)}"
        if timing := format_client_timing(route):
            yield "  Observed client timing · " + " · ".join(timing)
        if estimate := format_native_input(route.get("native_input")):
            yield f"  Prepared wire input · {estimate}"
        if "http" in route:
            yield "  " + format_wire(route["http"], transfers=route.get("http_transfers", ()))
        if activity := _format_route_stream_activity(route):
            yield f"  Stream activity · {activity}"
    if not dispatch_refused and (failure := summary.get("failure")):
        yield f"Provider diagnosis · {format_provider_failure(failure)}"
