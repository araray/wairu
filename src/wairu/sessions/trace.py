"""Private, metadata-only observations at Wairu dispatcher and council boundaries."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import queue
import re
import secrets
import shlex
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import MethodType
from typing import BinaryIO

from wairu.sessions.deferred_tools import TOOL_COMPACTION_EVENTS
from wairu.sessions.managed_accounting import saved_reply_accounting_pending
from wairu.sessions.trace_settlement import SETTLEMENT_EVENT, settlement_windows, validate_settlement
from wairu.sessions.trace_accounting import (
    ACCOUNTING_LOOKUP, ACCOUNTING_PENDING, AccountingProjection, format_accounting, format_accounting_handoffs, lookup_fields,
)
from wairu.sessions.trace_ancestry import (
    ACTIVE_ANCESTRY,
    ACTIVE_BINDINGS,
    LOCAL_ANCESTRY,
    LOCAL_BINDINGS,
    format_ancestry,
    inspect_ancestry,
    record_local_ancestry,
    record_ancestry,
    validate_ancestry,
)
from wairu.sessions.trace_bodies import HttpBodyWriter, body_policy, inspect_http_body
from wairu.sessions.trace_context import (
    PUBLIC_TOOLS,
    compare_contexts,
    format_context_diff,
    format_preparation_changes,
    manifest_fields,
)
from wairu.sessions.trace_council_inputs import COUNCIL_MEMORY_INPUT, CODE_SEARCH_RANKS, VOTER_PRIOR_BALLOTS
from wairu.sessions.trace_council_wire import (
    MAX_WIRE_REQUEST,
    PREPARED_BALLOTS,
    PREPARED_FINDINGS,
    PREPARED_MEMORY,
    PREPARED_PASSAGES,
    PREPARED_VOTER_BALLOTS,
    WIRE_BALLOTS,
    WIRE_FIELDS,
    WIRE_FINDINGS,
    WIRE_VOTER_BALLOTS,
    make_brief_probe,
    make_prepared_memory_probe,
    make_wire_probe,
    prepared_evidence,
    prepared_passages,
    unavailable_evidence,
)
from wairu.sessions.trace_http import (
    HTTP_KIND,
    HttpProjection,
    format_http,
    http_fields,
    inspect_http,
)
from wairu.sessions.trace_links import (
    describe_effect_link,
    effect_link,
    format_effect_link,
    inspect_local_effect,
    merge_result_links,
    model_start_link,
    proposal_link,
)
from wairu.sessions.trace_liveness import WRITER_LOCK, hold_writer_lock
from wairu.sessions.provider_failure import CONNECTION_SCOPE_FIELD, format_provider_status, format_route_transport_failure
from wairu.sessions.trace_provider import ProviderProjection, provider_fields, validate_scope
from wairu.sessions.trace_tool_calls import (
    RECENT_TOOL_CALLS,
    ToolTraceCall,
    describe_tool_call,
    observed_call,
    tool_call_timings,
    validate_argument_issue,
    validate_hook_observation,
)
from wairu.sessions.trace_tool_catalog import WIRE_TOOL_CATALOG, make_tool_catalog_probe
from wairu.sessions.trace_feedback import adapter_feedback_matches, validate_feedback_basis
from wairu.sessions.trace_darwin import (
    DARWIN_STOP, DARWIN_UPDATE, HOST_STOP_MESSAGES, DarwinTimeline, format_darwin_timeline, update_fields,
)
from wairu.sessions.headless_prompt import validate_prepared_system
from wairu.sessions.trace_worker_inputs import (
    WORKER_PREPARED_MEMORY,
    make_worker_memory_probe,
    validate_worker_input_basis,
    worker_input_matches,
)

logger = logging.getLogger(__name__)
_SCHEMA = "wairu.trace.v1"
_TURN_SCHEMA = "wairu.trace.v2"
_COUNCIL_SCHEMA = "wairu.trace.council.v1"
_PROVIDER_SCHEMA = "wairu.trace.v3"
_HTTP_SCHEMA = "wairu.trace.v4"
_ATTEMPT_SCHEMAS = (_PROVIDER_SCHEMA, _HTTP_SCHEMA)
_RECORD_LIMIT = 8192
_WRITE_BATCH = 32
_PROVIDER_KINDS = frozenset({"provider.observation", "provider.unavailable"})
_DARWIN_PHASES = frozenset({"plan", "think", "think.activity", "validate", "reflect", "finalize", "response_repair"})
_COUNCIL_KINDS = frozenset(
    {
        "council.opened",
        "owner.decided",
        "owner.paused",
        "owner.pause_resolved",
        "owner.retry_authorized",
        "owner.phase_retry_authorized",
        "seat.carried",
        "seat.started",
        "seat.returned",
        "seat.phase_started",
        "seat.phase_returned",
        "facilitator.started",
        "facilitator.returned",
        "round.sealed",
        "council.closed",
    }
)
_COUNCIL_STATUSES = frozenset(
    {
        "voted",
        "returned",
        "abstained",
        "failed",
        "timed_out",
        "identity_unknown",
        "route_mismatch",
        "destination_changed",
        "budget_denied",
        "budget_admission_busy",
        "budget_unconfirmed",
        "invalid_ballot",
        "invalid_findings",
        "engine_changed",
        "engine_incomplete",
        "host_dispatch_failed",
        "model_attempt_limit",
        "paused",
        "consulted",
        "partial",
        "invalid_challenges",
        "published",
        "no_source_ballots",
        "advisory",
        "unresolved",
        "ended",
    }
)
_RECEIPT_KINDS = frozenset({
    SETTLEMENT_EVENT,
    "attempt.reconciled", "effect.reconciled", "feedback.compacted", "feedback.offloaded", "tools.stalled",
    "check.local_fallback",
    *TOOL_COMPACTION_EVENTS,
    "turn.replayed", "turn.suspended", "turn.cancelled", "turn.paused", "turn.resumed",
})
_KINDS = frozenset(
    {
        "run.started",
        "run.closed",
        "attempt.started",
        "attempt.returned",
        "attempt.failed",
        "attempt.usage",
        "round.rejected",
        "call.proposed",
        "call.unknown",
        "call.denied",
        "call.blocked",
        "approval.requested",
        "approval.granted",
        "approval.denied",
        "effect.started",
        "effect.succeeded",
        "effect.failed",
        "effect.detached",
        "effect.unconfirmed",
    }
)


def _council_phase_fields(row):
    from wairu.sessions.council_engine import DARWIN_COUNCIL_PHASES

    phase, call = row.get("phase"), row.get("model_call")
    if not isinstance(phase, str) or phase not in DARWIN_COUNCIL_PHASES or type(call) is not int or call < 1:
        raise ValueError("Invalid Council model phase")
    return {"phase": phase, "model_call": call}


def _worker_scope(value):
    if (
        not isinstance(value, dict) or set(value) != {"batch", "member", "origin", "iteration", "generation", "after"}
        or not isinstance(value["batch"], str) or not re.fullmatch(r"[0-9a-f]{32}", value["batch"])
        or any(type(value[key]) is not int or not 0 <= value[key] < 2**63 for key in value if key != "batch")
        or not 1 <= value["member"] <= 128 or not 1 <= value["origin"] <= value["generation"]
        or value["after"] < 1
    ):
        raise ValueError("Invalid worker trace scope")
    return value.copy()


def _encode_record(row):
    encoded = json.dumps(row, separators=(",", ":")) + "\n"
    if len(encoded) > _RECORD_LIMIT and (manifest := row.get("context_manifest")):
        manifest.pop("preparation", None)
        manifest.pop("preparation_v2", None)
        manifest.pop("preparation_v3", None)
        encoded = json.dumps(row, separators=(",", ":")) + "\n"
        if len(encoded) > _RECORD_LIMIT:
            row.pop("context_manifest")
            encoded = json.dumps(row, separators=(",", ":")) + "\n"
    return encoded


@lru_cache(maxsize=32)
def _trace_parameters(target, *, bound=False):
    inspected = MethodType(target, object()) if bound else target
    return frozenset(inspect.signature(inspected).parameters)


def _workflow_model_scope(value):
    fields = {"workflow", "call_id", "step", "approval_sequence", "start_sequence"}
    if (not isinstance(value, dict) or value.keys() != fields
            or not all(isinstance(value[key], str) and re.fullmatch(r"[0-9a-f]{32}", value[key])
                       for key in ("workflow", "call_id"))
            or not isinstance(step := value["step"], str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}(?::[1-9][0-9]{0,2})?", step)
            or any(type(value[key]) is not int for key in ("approval_sequence", "start_sequence"))
            or not 1 < value["approval_sequence"] < value["start_sequence"] < 2**63):
        raise ValueError("Invalid workflow model trace binding")
    return value.copy()


class TraceRecorder:
    """One ordered producer on the host loop and one private file writer."""

    def __init__(
        self,
        path: Path,
        capacity: int = 512,
        *,
        turn_id: str | None = None,
        council_id: str | None = None,
        worker: dict | None = None,
        workflow_model: dict | None = None,
        provider_attempts: bool = False,
        trace_context: bool = False,
        trace_http: bool = False,
        trace_http_bodies: int | None = None,
        body_workspace: Path | str | None = None,
        agent_turn: bool = False,
        darwin_timeline: bool = False,
        draft_context=None,
        private_worker: bool = False,
    ):
        turn = uuid.UUID(turn_id).hex if turn_id is not None else None
        if turn and council_id is not None:
            raise ValueError("Choose one trace boundary")
        if workflow_model is not None and (turn or council_id is not None or not provider_attempts):
            raise ValueError("Workflow model captures require their own provider trace")
        if darwin_timeline and (
            not agent_turn or not provider_attempts or council_id is not None or workflow_model or worker or draft_context
        ):
            raise ValueError("Darwin iteration capture requires its own agent trace")
        self.council_id = uuid.UUID(council_id).hex if council_id is not None else None
        self.workflow_model = _workflow_model_scope(workflow_model) if workflow_model is not None else None
        self._turn = turn
        if worker is not None:
            if not turn or not provider_attempts:
                raise ValueError("Worker captures require a recorded worker turn and provider tracing")
            worker = _worker_scope(worker)
        self._worker_bound = worker is not None
        if private_worker and (not self._worker_bound or not trace_context or trace_http or trace_http_bodies is not None):
            raise ValueError("Private memory workers require context capture without HTTP retention")
        self._private_worker = private_worker
        unix_time_ns = time.time_ns()
        retention = None
        if trace_http_bodies is not None:
            if type(trace_http_bodies) is not int or not 1 <= trace_http_bodies <= 1440:
                raise ValueError("HTTP body retention requires 1 to 1,440 minutes")
            retention = {"version": 1, "expires_at": unix_time_ns // 1_000_000_000 + 60 * trace_http_bodies}
            trace_http = True
        self._schema = (
            _HTTP_SCHEMA if trace_http else _PROVIDER_SCHEMA if provider_attempts else
            _COUNCIL_SCHEMA if self.council_id else _TURN_SCHEMA if turn else _SCHEMA
        )
        if (trace_context or trace_http) and not provider_attempts:
            raise ValueError("Context comparison and HTTP capture require provider attempt tracing")
        if draft_context is not None and (not turn or not trace_context or worker is not None):
            raise ValueError("Tracked drafts require a foreground coding trace with context")
        self._draft_context = draft_context
        self._darwin_timeline = darwin_timeline
        self._darwin_stopped = False
        self._context_key = (draft_context.key if draft_context is not None
                             else secrets.token_bytes(32) if trace_context else None)
        self._http_key = secrets.token_bytes(32) if trace_http else None
        self.path = Path(path).absolute()
        self._file = os.fdopen(
            os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        self._queue = queue.SimpleQueue()
        self._writer_done: Future[None] = Future()
        self._close_lock = threading.Lock()
        self._closing = False
        self._capacity = capacity
        self._seq = 0
        self._attempt = 0
        self._stream_text_sample: ContextVar[list[int] | None] = ContextVar("stream_text_sample", default=None)
        self._context_bindings: dict = {}
        self._worker_input_probe = None
        self._feedback_probe = None
        self._headless_system = None
        self._worker_history = ()
        self._call = 0
        self._dropped = 0
        self._run = uuid.uuid4().hex
        self._start = time.monotonic_ns()
        self._http_bodies = None
        boundary = ("workflow_model" if self.workflow_model else "model_council" if self.council_id else
                    "agent_turn" if agent_turn else "lite_dispatcher")
        header = self._record(
            "run.started",
            boundary=boundary,
            fidelity="semantic",
            unix_time_ns=unix_time_ns,
            **({"writer_liveness": WRITER_LOCK} if hold_writer_lock(self._file) else {}),
            **({"turn": turn} if turn else {}),
            **({"council": self.council_id} if self.council_id else {}),
            **({"worker": worker} if worker else {}),
            **({"workflow_model": self.workflow_model} if self.workflow_model else {}),
            **({"darwin_timeline": 1} if darwin_timeline else {}),
            **({"context_comparison": True} if trace_context else {}),
            **({"draft_context_tracked": True} if draft_context is not None else {}),
            **({"http_bodies": retention} if retention else {}),
        )
        self._thread = threading.Thread(target=self._run_writer, name="wairu-trace", daemon=True)
        try:
            # Publish the identity before the host can dispatch or be interrupted.
            self._file.write(json.dumps(header, separators=(",", ":")) + "\n")
            self._thread.start()
        except BaseException:
            self._file.close()
            raise
        if retention:
            try:
                info = os.fstat(self._file.fileno())
                self._http_bodies = HttpBodyWriter(
                    self._run, info.st_dev, info.st_ino, retention["expires_at"], workspace=body_workspace,
                    reclaim_expired=True,
                )
            except (OSError, RuntimeError):
                logger.debug("HTTP body writer could not be started")

    def capture_identity(self) -> tuple[str, int, int]:
        """Identify the file opened by this writer, even if its path is replaced."""
        info = os.fstat(self._file.fileno())
        return self._run, info.st_dev, info.st_ino

    def darwin_request_link(self, request) -> dict | None:
        """Return the next adapter observation coordinate for this recorded turn."""
        if not self._darwin_timeline or self._turn is None:
            return None
        return {"run": self._run, "request": request.id, "ordinal": request.ordinal + 1}

    def darwin_tool_link(self, turn_id: str, call: int) -> dict | None:
        if self._darwin_timeline and turn_id == self._turn:
            return {"run": self._run, "call": call}
        return None

    def _record(self, kind, **fields):
        self._seq += 1
        return {
            "schema": self._schema,
            "run": self._run,
            "seq": self._seq,
            "elapsed_ns": time.monotonic_ns() - self._start,
            "kind": kind,
            **fields,
        }

    def _event(self, kind, **fields):
        if self._private_worker and kind not in {
            "attempt.started", "attempt.returned", "attempt.failed", "attempt.usage",
            "provider.observation", "provider.unavailable",
        }:
            return False
        row = self._record(kind, **fields)
        # Only the host producer can add records. The writer can only lower
        # this count while the producer checks capacity and adds a record.
        if self._capacity > 0 and self._queue.qsize() >= self._capacity:
            self._dropped += 1
            return False
        self._queue.put(row)
        return True

    def _run_writer(self):
        try:
            self._write()
        except Exception as exc:
            logger.warning("Session trace writer stopped (%s)", type(exc).__name__)
        finally:
            try:
                self._file.close()
            except OSError as exc:
                logger.warning("Session trace close failed (%s)", type(exc).__name__)
            finally:
                self._writer_done.set_result(None)

    def _write(self):
        failed = False
        with self._file:
            while (row := self._queue.get()) is not None:
                if failed:
                    continue
                rows = [row]
                closed = False
                for _ in range(_WRITE_BATCH - 1):
                    try:
                        row = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if row is None:
                        closed = True
                        break
                    rows.append(row)
                try:
                    # Line buffering flushes this whole batch. A single
                    # available record still publishes without a timer.
                    self._file.write("".join(_encode_record(item) for item in rows))
                except OSError as exc:
                    logger.warning("Session trace writer failed (%s)", type(exc).__name__)
                    failed = True
                if closed:
                    return

    @contextmanager
    def bind_context_sequences(
        self, instructions: int | None, pressure: int | None, retry: int | None = None,
        *, ancestry: dict | None = None, active_ancestry: dict | None = None,
        local_ancestry: dict | None = None,
        model_start: tuple[int, int] | None = None, worker_input=None,
        foreground_feedback=None, headless_prompt=None,
    ):
        previous = self._context_bindings, self._worker_input_probe, self._feedback_probe, self._headless_system
        self._context_bindings = {
            f"{kind}_sequence": at
            for kind, at in (("instruction", instructions), ("pressure", pressure), ("context_retry", retry))
            if at is not None
        }
        if ancestry is not None:
            self._context_bindings["history_ancestry"] = ancestry
        if active_ancestry is not None:
            self._context_bindings[ACTIVE_ANCESTRY] = active_ancestry
        if local_ancestry is not None:
            self._context_bindings[LOCAL_ANCESTRY] = local_ancestry
        if model_start is not None:
            self._context_bindings.update(step=model_start[0], journal_seq=model_start[1])
        self._worker_input_probe = worker_input
        self._feedback_probe = foreground_feedback
        self._headless_system = None
        if headless_prompt is not None:
            self._context_bindings["headless_prompt_sequence"], self._headless_system = headless_prompt
        if foreground_feedback is not None:
            self._context_bindings["feedback_basis"] = foreground_feedback.basis
        if worker_input is not None:
            basis = dict(worker_input.basis)
            if "private_memory_count" in basis:
                self._context_bindings["worker_memory_count"] = basis.pop("private_memory_count")
            self._context_bindings["worker_input_basis"] = basis
            if self._worker_history:
                self._context_bindings["worker_history_positions"] = [position for position, _ in self._worker_history]
        try:
            yield
        finally:
            self._context_bindings, self._worker_input_probe, self._feedback_probe, self._headless_system = previous

    @property
    def captures_ancestry(self) -> bool:
        return self._turn is not None and self._context_key is not None and not self._private_worker

    @property
    def captures_worker_inputs(self) -> bool:
        return self._worker_bound and self._context_key is not None

    @property
    def captures_foreground_inputs(self) -> bool:
        return self.captures_ancestry and not self._worker_bound

    def select_worker_history(self, prefix) -> None:
        if not self.captures_worker_inputs or self._private_worker:
            return
        try:
            from llmcore.routing.context_manifest import prepared_history_selection

            self._worker_history = prepared_history_selection(self._context_key, prefix)
        except (ImportError, TypeError, ValueError):
            self._worker_history = ()

    def capture_ancestry(self, receipts) -> dict | None:
        key = self._context_key
        return record_ancestry(receipts, key) if self._turn is not None and key is not None else None

    def capture_local_ancestry(self, receipts, cut, handoff, *, active=False) -> dict:
        return record_local_ancestry(receipts, self._context_key, cut, handoff, active=active)

    def bind_handoff_projection(self, ancestry, handoff, reuse):
        from llmcore.routing.context_manifest import handoff_context_identity

        if not ancestry or ancestry.get("projection_sha256") != reuse["base_sha256"]:
            return ancestry
        return {
            **ancestry, "identity": handoff_context_identity(self._context_key, handoff),
            "request_projection_sha256": reuse["projection_sha256"],
        }

    def mark_darwin_iteration(self):
        if self._darwin_timeline:
            return self._seq, time.monotonic_ns()
        return None

    def darwin_update(self, mark, update):
        sequence, started = mark
        self._event(DARWIN_UPDATE, **update_fields(update, sequence, time.monotonic_ns() - started))

    def darwin_stop(self, reason: str) -> None:
        if not self._darwin_timeline or reason not in HOST_STOP_MESSAGES:
            return
        with self._close_lock:
            if not self._closing and not self._darwin_stopped:
                self._darwin_stopped = True
                # Keep the terminal reason even when the sample queue is full.
                self._queue.put(self._record(DARWIN_STOP, reason=reason))

    @contextmanager
    def attempt(self, schemas: int, feedback: int, staged: int, *, darwin_phase: str | None = None):
        self._attempt += 1
        attempt = self._attempt
        self._event(
            "attempt.started", attempt=attempt, schemas=schemas, feedback=feedback, staged=staged,
            **(self._context_bindings if self._turn else {}),
            **({"darwin_phase": darwin_phase} if darwin_phase in _DARWIN_PHASES else {}),
        )
        sample: list[int] = []
        token = self._stream_text_sample.set(sample)
        terminal = "attempt.returned"
        try:
            yield
        except BaseException as exc:
            terminal = (ACCOUNTING_PENDING if self._turn and saved_reply_accounting_pending(exc) else "attempt.failed")
            raise
        finally:
            self._stream_text_sample.reset(token)
            fields = {"first_stream_text_at_ns": sample[0]} if sample else {}
            self._event(terminal, attempt=attempt, **fields)

    def first_stream_text(self):
        sample = self._stream_text_sample.get()
        if sample is not None and not sample:
            sample.append(time.monotonic_ns() - self._start)

    def usage(self, prompt, completion, *, source=None):
        self._event(
            "attempt.usage",
            attempt=self._attempt,
            prompt_tokens=prompt if type(prompt) is int else None,
            completion_tokens=completion if type(completion) is int else None,
            **({"usage_source": source} if source in ("provider", "estimate", "unclassified", "ledger") else {}),
        )

    def darwin_provider_options(self, *, tool_catalog=None):
        if self._schema not in _ATTEMPT_SCHEMAS:
            return {}
        return self._observation_options(
            {"attempt": self._attempt}, None, context_supported=True, tool_catalog=tool_catalog,
        )

    @property
    def captures_council_inputs(self) -> bool:
        return self.council_id is not None and self._context_key is not None

    def provider_options(self, method, *, council_inputs=None, tool_catalog=None, council_memory_count=None, **scope):
        if self._schema not in _ATTEMPT_SCHEMAS:
            return {}
        context = validate_scope(scope or {"attempt": self._attempt})
        memory = None
        if council_memory_count is not None:
            from wairu.sessions.trace_council_inputs import validate_council_memory_input

            if not self.captures_council_inputs or context.get("participant") != "seat" or council_inputs is None:
                raise ValueError("Private memory coverage requires a traced Council seat and its input basis")
            memory = validate_council_memory_input({"selected_count": council_memory_count})
        try:
            # A class method's function identity stays stable across instances.
            # A callable with a custom signature still needs bound inspection.
            if (inspect.ismethod(method) and not hasattr(method.__func__, "__signature__")
                    and not hasattr(method.__func__, "__wrapped__")):
                parameters = _trace_parameters(method.__func__, bound=True)
            else:
                parameters = inspect.signature(method).parameters
        except (ValueError, TypeError):
            parameters = {}
        if "attempt_observer" not in parameters:
            self._event("provider.unavailable", **context)
            return {}
        return self._observation_options(
            context, council_inputs, context_supported="attempt_context" in parameters, tool_catalog=tool_catalog,
            council_memory=memory,
        )

    def _observation_options(self, context, council_inputs, *, context_supported, tool_catalog=None, council_memory=None):
        private_input = self._private_worker or council_memory is not None
        wire_probe = None
        catalog_probe = None
        finding_count = None
        ballot_count = None
        basis = council_inputs[0] if council_inputs is not None else None
        voter_prior = basis.get(VOTER_PRIOR_BALLOTS) if basis is not None else None
        wire_requests = {}
        prepared = {}

        def observe_query(attempt_id, text):
            if memory_probe is not None:
                prepared[attempt_id] = {memory_field: memory_probe(text)}
                return
            evidence = brief_probe(text)
            fields = {PREPARED_PASSAGES: prepared_passages(evidence)}
            if WIRE_FINDINGS in evidence:
                fields[PREPARED_FINDINGS] = prepared_evidence(evidence[WIRE_FINDINGS])
            if WIRE_BALLOTS in evidence:
                key = PREPARED_VOTER_BALLOTS if voter_prior is not None else PREPARED_BALLOTS
                fields[key] = prepared_evidence(evidence[WIRE_BALLOTS])
            prepared[attempt_id] = fields

        def observe_body(observation):
            if self._http_bodies is not None:
                self._http_bodies.submit(observation)
            if (observation.direction == "request" and observation.offset == 0
                    and isinstance(data := observation.data, bytes) and 0 < len(data) <= MAX_WIRE_REQUEST):
                endpoint = getattr(observation, "endpoint", None)
                fields = wire_probe(data, endpoint=endpoint) if wire_probe is not None else {}
                if catalog_probe is not None:
                    fields[WIRE_TOOL_CATALOG] = catalog_probe(data, endpoint=endpoint)
                wire_requests[observation.attempt_id, observation.exchange] = len(data), endpoint, fields

        def observe_http(observation):
            try:
                fields = http_fields(observation)
            except ValueError:
                return False
            if (wire_probe is not None or catalog_probe is not None) and fields["http_phase"] == "request":
                candidate = wire_requests.pop((fields["provider_attempt"], fields["exchange"]), None)
                endpoint = fields.get("endpoint")
                if candidate is None or candidate[0] != fields.get("byte_count"):
                    unavailable = "incomplete_body"
                elif candidate[1] == endpoint or (candidate[1] is None and endpoint == "chat_completions"):
                    fields.update(candidate[2])
                    unavailable = None
                else:
                    unavailable = "unsupported_request"
                if unavailable:
                    if wire_probe is not None:
                        fields.update(unavailable_evidence(
                            unavailable, finding_count=finding_count, ballot_count=ballot_count,
                        ))
                    if catalog_probe is not None:
                        fields[WIRE_TOOL_CATALOG] = {"state": unavailable}
                if voter_prior is not None and WIRE_BALLOTS in fields:
                    fields[WIRE_VOTER_BALLOTS] = fields.pop(WIRE_BALLOTS)
            return self._event(HTTP_KIND, **context, **fields)

        policy = probe = memory_probe = None
        memory_field = PREPARED_MEMORY
        worker_input = self._worker_input_probe if council_memory is None else None
        feedback_count = len(worker_input.feedback) if worker_input is not None else None
        foreground = self._feedback_probe if not private_input else None
        feedback = worker_input.feedback if worker_input is not None else foreground.feedback if foreground else ()
        foreground_selected = 0
        headless_system_probed = False
        if (key := self._context_key or self._http_key) is not None and context_supported:
            try:
                from llmcore.routing.context_manifest import AttemptContextPolicy
            except ImportError:
                pass
            else:
                options = {}
                supported = _trace_parameters(AttemptContextPolicy)
                brief_probe = None
                capture_http = not private_input and self._http_key is not None
                inspect_wire = capture_http and "http_body_observer" in supported
                if (council_memory is None and council_inputs is not None and self._context_key is not None
                        and (inspect_wire or "prepared_query_observer" in supported)):
                    _, _, brief = council_inputs
                    try:
                        finding_count = basis.get("blind_findings", {}).get("count")
                        ballot_count = (voter_prior or basis).get("ballot_count")
                        brief_probe = make_brief_probe(
                            self._context_key, brief, basis["passage_count"],
                            finding_count=finding_count, ballot_count=ballot_count,
                        )
                    except (KeyError, TypeError, ValueError, RecursionError):
                        pass  # Unrecognized layouts still get whole-slot evidence.
                if capture_http and "http_observer" in supported:
                    options = {"capture_manifest": self._context_key is not None, "http_observer": observe_http}
                    if "http_body_observer" in supported:
                        if brief_probe is not None:
                            wire_probe = make_wire_probe(
                                brief_probe, finding_count=finding_count, ballot_count=ballot_count,
                            )
                        if tool_catalog is not None and self._context_key is not None and self.council_id is None:
                            try:
                                catalog_probe = make_tool_catalog_probe(self._context_key, tool_catalog)
                            except (AttributeError, TypeError, ValueError, RecursionError):
                                pass
                        if wire_probe is not None or catalog_probe is not None:
                            options["http_body_observer"] = observe_body
                        elif self._http_bodies is not None:
                            options["http_body_observer"] = self._http_bodies.submit
                if (council_inputs is not None or worker_input is not None or self._headless_system is not None
                        ) and "text_probe" in supported:
                    try:
                        from llmcore.routing.context_manifest import (
                            PreparedTextProbe,
                            prepared_text_identity,
                        )
                    except ImportError:
                        pass  # Older producers can still record the host basis.
                    else:
                        if worker_input is not None:
                            system, brief = worker_input.system, worker_input.query
                        elif council_inputs is not None:
                            _, system, brief = council_inputs
                        else:
                            system, brief = self._headless_system, None
                            headless_system_probed = True
                        probe = PreparedTextProbe(
                            system=prepared_text_identity(self._context_key, system),
                            query=prepared_text_identity(self._context_key, brief) if brief is not None else None,
                        )
                        options["text_probe"] = probe
                        if probe.query is not None and "prepared_query_observer" in supported:
                            try:
                                if council_memory is not None:
                                    memory_probe = make_prepared_memory_probe(
                                        self._context_key, brief, council_memory["selected_count"],
                                    )
                                elif (self._private_worker and worker_input is not None
                                      and worker_input.memory_span is not None):
                                    memory_field = WORKER_PREPARED_MEMORY
                                    memory_probe = make_worker_memory_probe(self._context_key, worker_input)
                            except (KeyError, TypeError, ValueError, RecursionError):
                                pass  # Preserve legacy whole-query confirmation.
                            if brief_probe is not None or memory_probe is not None:
                                options["prepared_query_observer"] = observe_query
                if feedback and "feedback_probes" in supported:
                    from wairu.sessions.trace_feedback import prepared_feedback_probes

                    options["feedback_probes"] = prepared_feedback_probes(feedback, key)
                    if foreground is not None:
                        foreground_selected = len(feedback)
                if worker_input is not None and self._worker_history and "history_probes" in supported:
                    options["history_probes"] = tuple(probe for _, probe in self._worker_history)
                if not private_input and "capture_native_input" in supported:
                    options["capture_native_input"] = True
                if self._context_key is not None or options:
                    policy = AttemptContextPolicy(key, PUBLIC_TOOLS, **options)

        # The callback retains only the bounded basis and keyed expectations.
        code_ranks = basis.get(CODE_SEARCH_RANKS) if basis is not None else None
        if basis is not None:
            basis = {key: value for key, value in basis.items() if key not in {CODE_SEARCH_RANKS, VOTER_PRIOR_BALLOTS}}
        input_prefix = "facilitator_input" if context.get("participant") == "facilitator" else "council_input"
        draft = self._draft_context if council_memory is None and self._context_bindings.get("step") == 0 else None

        def observe(observation):
            try:
                fields = provider_fields(observation)
            except ValueError:
                return False
            if private_input:
                fields.pop("http_observation", None)
            if basis is not None and fields["phase"] == "resolved":
                fields[f"{input_prefix}_basis"] = basis
                if council_memory is not None:
                    fields[COUNCIL_MEMORY_INPUT] = council_memory
                if code_ranks is not None:
                    fields[CODE_SEARCH_RANKS] = code_ranks
                if voter_prior is not None:
                    fields[VOTER_PRIOR_BALLOTS] = voter_prior
            if self._context_key is not None and (manifest := getattr(observation, "context_manifest", None)) is not None:
                if not private_input:
                    try:
                        fields["context_manifest"] = manifest_fields(manifest)
                    except (AttributeError, TypeError, ValueError):
                        pass  # Preserve attempt metadata even if optional evidence is malformed.
                if foreground_selected and fields["phase"] == "adapter_entered":
                    try:
                        matches = adapter_feedback_matches(manifest, fields.get("messages"), foreground_selected)
                        if matches is not None:
                            fields["feedback_matches"] = matches
                    except (AttributeError, TypeError, ValueError):
                        pass
                if headless_system_probed and fields["phase"] == "adapter_entered":
                    try:
                        [system] = [item for item in manifest.prepared_text if item.source == "system"]
                        fields["headless_system"] = validate_prepared_system(
                            {"status": system.status, "position": system.position}, fields.get("messages"),
                        )
                    except (AttributeError, TypeError, ValueError):
                        pass
                if feedback_count is not None and probe is not None and fields["phase"] == "adapter_entered":
                    try:
                        matches = worker_input_matches(
                            manifest, fields.get("messages"), feedback_count,
                            len(self._worker_history) if "context_manifest" in fields else 0,
                        )
                        if "history" in matches:
                            fields["worker_history_matches"] = matches.pop("history")
                        fields["worker_input_matches"] = matches
                        fields.update(prepared.pop(fields["provider_attempt"], {}))
                    except (AttributeError, TypeError, ValueError):
                        pass
                elif basis is not None and probe is not None and fields["phase"] == "adapter_entered":
                    from wairu.sessions.trace_council_inputs import validate_council_input_matches

                    try:
                        if len(manifest.prepared_text) == 2:
                            fields[f"{input_prefix}_matches"] = validate_council_input_matches({
                                row.source: {"position": row.position, "status": row.status}
                                for row in manifest.prepared_text
                            }, fields.get("messages"))
                            fields.update(prepared.pop(fields["provider_attempt"], {}))
                    except (AttributeError, TypeError, ValueError):
                        pass
            if draft is not None and fields["phase"] == "adapter_entered":
                try:
                    fields["draft_context"] = draft.compare(fields, fields.get("context_manifest"))
                except (TypeError, ValueError):
                    fields["draft_context"] = {"status": "adapter_input_unavailable"}
            return self._event("provider.observation", **context, **fields)

        return {"attempt_observer": observe, **({"attempt_context": policy} if policy else {})}

    def round_rejected(self, *, issue=None) -> None:
        from wairu.sessions.tool_outcomes import valid_tool_proposal_issue

        self._event("round.rejected", attempt=self._attempt,
                    **({"issue": issue} if valid_tool_proposal_issue(issue) else {}))

    def propose(self, name: str, *, catalog=None, step=None, proposal_sequence=None, invocation=None) -> int:
        self._call += 1
        self._event(
            "call.proposed",
            attempt=self._attempt,
            call=self._call,
            tool=name if name in PUBLIC_TOOLS else "other",
            **({"catalog": catalog} if catalog is not None else {}),
            **({"step": step, "proposal_sequence": proposal_sequence, "invocation": invocation}
               if self._turn and proposal_sequence is not None else {}),
        )
        return self._call

    def tool_event(
        self, kind: str, call: int, *, journal_seq: int | None = None, step: int | None = None,
        tool: str | None = None, proposal_sequence: int | None = None, approval_sequence: int | None = None,
        effect_sequence: int | None = None,
        hook: dict | None = None,
        argument_issue: dict | None = None,
    ):
        fields = {}
        if self._turn and journal_seq is not None:
            fields = {"journal_seq": journal_seq, "step": step, "proposal_sequence": proposal_sequence}
            if tool is not None:
                fields["tool"] = tool if tool in PUBLIC_TOOLS else "other"
            if approval_sequence is not None:
                fields["approval_sequence"] = approval_sequence
            if effect_sequence is not None:
                fields["effect_sequence"] = effect_sequence
        if hook is not None:
            fields["hook"] = validate_hook_observation(hook, kind)
        if argument_issue is not None:
            if "tool" in argument_issue and argument_issue["tool"] not in PUBLIC_TOOLS:
                argument_issue = {key: argument_issue[key] for key in ("code", "call")}
            fields["argument_issue"] = validate_argument_issue(argument_issue, kind)
        self._event(kind, attempt=self._attempt, call=call, **fields)

    def receipt(self, kind: str, journal_seq: int) -> None:
        """Link to the durable event without copying any of its contents."""
        if self._turn and kind in _RECEIPT_KINDS:
            self._event(kind, journal_seq=journal_seq)

    @property
    def captures_model_settlement(self) -> bool:
        return self._turn is not None

    def model_settlement(self, step, journal_seq, *, recovered, confirmation, receipt, marks):
        windows = {
            key: [start - self._start, end - self._start]
            for key, (start, end) in settlement_windows(receipt, confirmation, marks).items()
        }
        attempt = {"attempt": self._attempt} if not recovered and self._attempt else {}
        self._event(SETTLEMENT_EVENT, step=step, journal_seq=journal_seq, recovered=recovered,
                    windows=windows, **attempt)

    def accounting_lookup(self, observation, *, step: int, journal_seq: int, source: str) -> None:
        if self._turn or self.council_id:
            self._event(ACCOUNTING_LOOKUP, step=step, journal_seq=journal_seq, **lookup_fields({
                "source": source, "outcome": observation.outcome, "lookup_ns": observation.elapsed_ns,
                "status_code": observation.status_code,
            }))

    def council_event(
        self,
        kind: str,
        *,
        number=None,
        revision=None,
        attempt=None,
        ordinal=None,
        status=None,
        prompt_tokens=None,
        completion_tokens=None,
        journal_seq=None,
        late_at=None,
        model_call=None,
        phase=None,
    ) -> None:
        """Queue only fixed vocabulary and numerical measurements from the host."""
        if not self.council_id or kind not in _COUNCIL_KINDS:
            raise ValueError("Invalid council observation")
        fields = {
            k: v
            for k, v in (
                ("round", number),
                ("brief_revision", revision),
                ("attempt", attempt),
                ("ordinal", ordinal),
                ("journal_seq", journal_seq),
                ("late_at", late_at),
            )
            if type(v) is int and v > 0
        }
        if status in _COUNCIL_STATUSES:
            fields["status"] = status
        if kind in {"seat.phase_started", "seat.phase_returned"}:
            fields.update(_council_phase_fields({"model_call": model_call, "phase": phase}))
        if kind in {"seat.returned", "seat.phase_returned", "facilitator.returned"}:
            fields["prompt_tokens"] = prompt_tokens if type(prompt_tokens) is int else None
            fields["completion_tokens"] = (
                completion_tokens if type(completion_tokens) is int else None
            )
        self._event(kind, **fields)

    def _begin_close(self, exit_code: int) -> None:
        # Closing happens after processing stops. The reserved final observation
        # reports overflow even if the last producer event was dropped.
        with self._close_lock:
            if not self._closing:
                self._closing = True
                self._queue.put(self._record("run.closed", dropped=self._dropped, exit_code=exit_code))
                self._queue.put(None)

    def close(self, exit_code: int) -> None:
        self._begin_close(exit_code)
        self._writer_done.result()
        if self._http_bodies is not None:
            self._http_bodies.close()

    async def aclose(self, exit_code: int) -> None:
        self._begin_close(exit_code)
        try:
            await asyncio.shield(asyncio.wrap_future(self._writer_done))
        finally:
            if self._http_bodies is not None:
                await asyncio.to_thread(self._http_bodies.close)


class TraceProjection:
    """Incrementally validate and project the same records used for offline inspection."""

    def __init__(self, *, include_context: bool = False):
        self.include_context = include_context
        self.kinds: Counter = Counter()
        self.seq = self.gaps = 0
        self.closed = False
        self.exit_code = None
        self.run_id = self.turn_id = self.council_id = None
        self.worker = self.workflow_model = None
        self.darwin_timeline = None
        self.outcomes: Counter = Counter()
        self.participants: dict[tuple[int, int, int], dict] = {}
        self.provider_projection = ProviderProjection(include_context=include_context)
        self.transport_projection = HttpProjection(include_context=include_context)
        self.accounting = AccountingProjection()
        self.context_comparison = False
        self.draft_context_tracked = False
        self.retention = None
        self.context_bindings: dict[str, dict[int, int]] = {
            "instruction": {}, "pressure": {}, "context_retry": {},
        }
        self.history_bindings: dict[int, dict] = {}
        self.active_history_bindings: dict[int, dict] = {}
        self.local_history_bindings: dict[int, dict] = {}
        self.effect_links: dict[int, dict] = {}
        self.tool_calls: dict[int, ToolTraceCall] = {}
        self.darwin_phases: dict[int, str] = {}
        self.schema = _SCHEMA
        self.has_writer_lock = False

    def accept_line(self, line: bytes) -> dict | None:
        if len(line) > _RECORD_LIMIT:
            raise ValueError("oversize trace record")
        if self.closed:
            raise ValueError("data after closed trace")
        if not line.endswith(b"\n"):
            return None
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("invalid trace record")
        self.accept(row)
        return row

    def _read_header(self, row):
        self.has_writer_lock = row.get("writer_liveness") == WRITER_LOCK
        self.run_id = row.get("run")
        self.schema = row.get("schema")
        if self.schema in _ATTEMPT_SCHEMAS and (
            row.get("kind") != "run.started" or ("turn" in row and "council" in row)
        ):
            raise ValueError("Invalid provider trace header")
        self.context_comparison = self.schema in _ATTEMPT_SCHEMAS and row.get("context_comparison") is True
        if "http_bodies" in row:
            if self.schema != _HTTP_SCHEMA:
                raise ValueError("HTTP body retention requires an HTTP trace")
            self.retention = body_policy(row["http_bodies"], row.get("unix_time_ns"))
        if self.schema == _TURN_SCHEMA or (self.schema in _ATTEMPT_SCHEMAS and "turn" in row):
            self.turn_id = row.get("turn")
            if not isinstance(self.turn_id, str) or not re.fullmatch(r"[0-9a-f]{32}", self.turn_id):
                raise ValueError("invalid trace turn identity")
        elif self.schema == _COUNCIL_SCHEMA or (self.schema in _ATTEMPT_SCHEMAS and "council" in row):
            self.council_id = row.get("council")
            if (
                row.get("kind") != "run.started"
                or not isinstance(self.council_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", self.council_id)
            ):
                raise ValueError("Invalid council trace identity")
        if "worker" in row:
            if not self.turn_id or self.schema not in _ATTEMPT_SCHEMAS:
                raise ValueError("Invalid worker trace boundary")
            self.worker = _worker_scope(row["worker"])
        if "workflow_model" in row:
            if (self.turn_id or self.council_id or self.schema not in _ATTEMPT_SCHEMAS
                    or row.get("boundary") != "workflow_model"):
                raise ValueError("Invalid workflow model trace boundary")
            self.workflow_model = _workflow_model_scope(row["workflow_model"])
        elif row.get("boundary") == "workflow_model":
            raise ValueError("Missing workflow model trace binding")
        if "darwin_timeline" in row:
            if (type(row["darwin_timeline"]) is not int or row["darwin_timeline"] != 1
                    or row.get("boundary") != "agent_turn" or self.worker or self.council_id or self.workflow_model
                    or self.schema not in _ATTEMPT_SCHEMAS):
                raise ValueError("Invalid Darwin iteration trace boundary")
            self.darwin_timeline = DarwinTimeline()
        if "draft_context_tracked" in row:
            if (row["draft_context_tracked"] is not True or not self.turn_id or self.darwin_timeline is not None
                    or not self.context_comparison or self.worker is not None):
                raise ValueError("Invalid tracked draft context scope")
            self.draft_context_tracked = True

    def accept(self, row):
        if self.run_id is None:
            self._read_header(row)
        if (
            self.schema not in (_SCHEMA, _TURN_SCHEMA, _COUNCIL_SCHEMA, *_ATTEMPT_SCHEMAS)
            or row.get("schema") != self.schema
        ):
            raise ValueError("invalid trace schema")
        kind, number = row.get("kind"), row.get("seq")
        if self.council_id:
            allowed_kinds = _COUNCIL_KINDS | {"run.started", "run.closed", ACCOUNTING_LOOKUP}
            for field in ("brief_revision", "attempt"):
                if field in row and (type(row[field]) is not int or row[field] < 1):
                    raise ValueError("Invalid council revision or attempt")
            if kind in {"seat.phase_started", "seat.phase_returned"}:
                _council_phase_fields(row)
            if "status" in row:
                if not isinstance(row["status"], str) or row["status"] not in _COUNCIL_STATUSES:
                    raise ValueError("Invalid council trace outcome")
                self.outcomes[row["status"]] += 1
        elif self.workflow_model:
            allowed_kinds = {"run.started", "run.closed", "attempt.started", "attempt.returned", "attempt.failed"}
            if kind in (_PROVIDER_KINDS | {HTTP_KIND, "attempt.started", "attempt.returned", "attempt.failed"}):
                if type(row.get("attempt")) is not int or row["attempt"] != 1:
                    raise ValueError("A workflow model capture has one logical request")
        else:
            allowed_kinds = _KINDS | _RECEIPT_KINDS | {ACCOUNTING_LOOKUP, ACCOUNTING_PENDING} if self.turn_id else _KINDS
        if self.schema in _ATTEMPT_SCHEMAS:
            allowed_kinds = allowed_kinds | _PROVIDER_KINDS
        if self.schema == _HTTP_SCHEMA:
            allowed_kinds = allowed_kinds | {HTTP_KIND}
        if self.darwin_timeline is not None:
            allowed_kinds = allowed_kinds | {DARWIN_UPDATE, DARWIN_STOP}
        if (
            type(number) is not int
            or number <= self.seq
            or row.get("run") != self.run_id
            or not isinstance(kind, str)
            or kind not in allowed_kinds
            or not isinstance(self.run_id, str)
            or not re.fullmatch(r"[0-9a-f]{32}", self.run_id)
        ):
            raise ValueError("invalid trace sequence or run identity")
        if (
            kind in _RECEIPT_KINDS or (self.council_id and "journal_seq" in row)
        ) and (type(row.get("journal_seq")) is not int or row["journal_seq"] < 1):
            raise ValueError("invalid trace journal cursor")
        if kind == SETTLEMENT_EVENT:
            validate_settlement(row)
        if kind == ACCOUNTING_PENDING and (type(row.get("attempt")) is not int or row["attempt"] < 1):
            raise ValueError("Invalid accounting handoff attempt")
        if "darwin_phase" in row:
            phase, attempt = row["darwin_phase"], row.get("attempt")
            if (kind != "attempt.started" or not isinstance(phase, str) or phase not in _DARWIN_PHASES
                    or type(attempt) is not int or attempt < 1 or attempt in self.darwin_phases):
                raise ValueError("Invalid Darwin model phase")
            self.darwin_phases[attempt] = phase
        start_link = model_start_link(row, turn_bound=self.turn_id is not None)
        proposal_link(row, turn_bound=self.turn_id is not None)
        if "feedback_basis" in row:
            if self.worker is not None or not self.context_comparison or start_link is None or start_link["step"] < 1:
                raise ValueError("Feedback basis requires an opted-in foreground request start")
            basis = validate_feedback_basis(row["feedback_basis"], start_link["journal_seq"])
            if type(row.get("feedback")) is not int or row["feedback"] != basis["count"] + 1:
                raise ValueError("Prepared feedback count differs from its request envelope")
        if "feedback_matches" in row and (
            self.turn_id is None or self.worker is not None or not self.context_comparison or kind != "provider.observation"
        ):
            raise ValueError("Feedback matches require an opted-in foreground trace")
        if "headless_prompt_sequence" in row and (
            self.worker is not None or not self.context_comparison or start_link is None
            or type(row["headless_prompt_sequence"]) is not int
            or not 1 < row["headless_prompt_sequence"] < start_link["journal_seq"]
        ):
            raise ValueError("Headless prompt binding requires an opted-in request start")
        if "headless_system" in row and (
            self.turn_id is None or self.worker is not None or not self.context_comparison or kind != "provider.observation"
        ):
            raise ValueError("Headless system observation requires an opted-in foreground trace")
        if {"worker_input_basis", "worker_history_positions", "worker_memory_count"} & row.keys():
            if self.worker is None or not self.context_comparison or start_link is None:
                raise ValueError("Worker input basis requires an opted-in worker request start")
            basis = validate_worker_input_basis(row.get("worker_input_basis"))
            if "worker_history_positions" in row:
                basis = {**basis, "history_positions": row["worker_history_positions"]}
            if "worker_memory_count" in row:
                if self.schema == _HTTP_SCHEMA:
                    raise ValueError("Private worker memory requires a capture without HTTP observations")
                basis = {**basis, "private_memory_count": row["worker_memory_count"]}
            validate_worker_input_basis(basis)
        link = effect_link(row, turn_bound=self.turn_id is not None)
        if link and kind != "effect.started":
            at = link["journal_seq"]
            self.effect_links[at] = merge_result_links(self.effect_links.get(at), link)
        for source, bindings in self.context_bindings.items():
            if (field := f"{source}_sequence") not in row:
                continue
            attempt, at = row.get("attempt"), row[field]
            if (
                kind != "attempt.started" or self.turn_id is None or type(attempt) is not int
                or attempt < 1 or type(at) is not int or at < 1 or attempt in bindings
            ):
                raise ValueError(f"Invalid trace {source} binding")
            bindings[attempt] = at
        for field, bindings, scope in (
            ("history_ancestry", self.history_bindings, None),
            (ACTIVE_ANCESTRY, self.active_history_bindings, "active"),
            (LOCAL_ANCESTRY, self.local_history_bindings, "local"),
        ):
            if field not in row:
                continue
            attempt = row.get("attempt")
            if (
                kind != "attempt.started" or self.turn_id is None or not self.context_comparison
                or type(attempt) is not int or attempt < 1 or attempt in bindings
                or (scope and start_link is None)
                or (scope == "active" and (self.worker is not None or start_link["step"] < 1))
                or (scope == "local" and attempt in self.history_bindings)
                or (scope is None and attempt in self.local_history_bindings)
            ):
                raise ValueError("Invalid trace history ancestry binding")
            ancestry = validate_ancestry(row[field], local_scope=scope)
            if scope and any(cut["source_turn"] != self.turn_id or cut["sequence"] >= start_link["journal_seq"]
                              for cut in ancestry["cuts"]):
                raise ValueError("Local history ancestry belongs to another turn or model request")
            if self.include_context:
                bindings[attempt] = ancestry
            else:
                bindings[attempt] = {"coverage": ancestry["coverage"], "cuts": len(ancestry["cuts"])}
        if kind in _PROVIDER_KINDS:
            if ("participant" in row) != bool(self.council_id):
                raise ValueError("Invalid provider trace host")
            if "context_manifest" in row and (not self.context_comparison or kind != "provider.observation"):
                raise ValueError("Context manifest requires an opted-in provider trace")
            if "draft_context" in row and (not self.draft_context_tracked or kind != "provider.observation"):
                raise ValueError("Draft context comparison requires a tracked draft")
            if "http_observation" in row and (self.schema != _HTTP_SCHEMA or kind != "provider.observation"):
                raise ValueError("HTTP observation requires an opted-in provider trace")
            input_fields = {"council_input_basis", "council_input_matches",
                            "facilitator_input_basis", "facilitator_input_matches", PREPARED_PASSAGES, PREPARED_BALLOTS,
                            CODE_SEARCH_RANKS, COUNCIL_MEMORY_INPUT, VOTER_PRIOR_BALLOTS,
                            PREPARED_VOTER_BALLOTS, PREPARED_FINDINGS, PREPARED_MEMORY}
            if (input_fields & row.keys()) and (
                not self.context_comparison or not self.council_id or kind != "provider.observation"
            ):
                raise ValueError("Council inputs require an opted-in council trace")
            if ({"worker_input_matches", "worker_history_matches", WORKER_PREPARED_MEMORY} & row.keys()) and (
                self.worker is None or not self.context_comparison or kind != "provider.observation"
            ):
                raise ValueError("Worker inputs require an opted-in worker trace")
            if WORKER_PREPARED_MEMORY in row and self.schema == _HTTP_SCHEMA:
                raise ValueError("Prepared private worker lessons require a protected capture")
            self.provider_projection.accept(row)
        elif kind == HTTP_KIND:
            if ("participant" in row) != bool(self.council_id):
                raise ValueError("Invalid HTTP observation host")
            if WIRE_FIELDS & row.keys() and not (self.context_comparison and self.council_id):
                raise ValueError("Council HTTP evidence requires an opted-in council context trace")
            if WIRE_TOOL_CATALOG in row and not (self.context_comparison and not self.council_id):
                raise ValueError("HTTP tool catalog evidence requires an opted-in coding context trace")
            self.transport_projection.accept(row, validate_scope(row))
        elif kind == ACCOUNTING_LOOKUP:
            self.accounting.accept(row)
        if self.council_id and kind in {
            "seat.started",
            "seat.returned",
            "facilitator.started",
            "facilitator.returned",
        }:
            from wairu.sessions.council_decision import MAX_COUNCIL_ROUNDS

            round_number, ordinal = row.get("round"), row.get("ordinal")
            role, event = kind.split(".")
            elapsed = row.get("elapsed_ns")
            if (
                type(round_number) is not int
                or not 1 <= round_number <= MAX_COUNCIL_ROUNDS
                or type(elapsed) is not int
                or elapsed < 0
                or (role == "seat" and (type(ordinal) is not int or ordinal < 1))
                or (role == "facilitator" and ordinal is not None)
            ):
                raise ValueError("Invalid council participant observation")
            key = (round_number, ordinal or 0, row.get("attempt", 1))
            item = self.participants.setdefault(
                key,
                {
                    "round": round_number,
                    "role": role,
                    **({"ordinal": ordinal} if ordinal else {}),
                    **{k: row[k] for k in ("brief_revision", "attempt") if k in row},
                    "outcome": "unconfirmed",
                    "duration_ns": None,
                },
            )
            if event == "started":
                item["started_ns"] = elapsed
            else:
                item["outcome"] = row.get("status", "unconfirmed")
                if "started_ns" in item:
                    if elapsed < item["started_ns"]:
                        raise ValueError("Invalid council participant duration")
                    item["duration_ns"] = elapsed - item["started_ns"]
            if "journal_seq" in row:
                item["journal_seq"] = row["journal_seq"]
            if "late_at" in row:
                if (
                    event != "returned" or type(row["late_at"]) is not int
                    or not 0 < row["late_at"] < row.get("journal_seq", 0)
                ):
                    raise ValueError("Invalid council pause cursor")
                item["late_at"] = row["late_at"]
        self.gaps += number - self.seq - 1
        if self.darwin_timeline is not None:
            self.darwin_timeline.accept(row, number)
        call = observed_call(row)
        if "hook" in row:
            if call is None:
                raise ValueError("Tool hook observations require a call number")
            validate_hook_observation(row["hook"], kind)
        if "argument_issue" in row:
            if call is None:
                raise ValueError("Tool argument issues require a call number")
            validate_argument_issue(row["argument_issue"], kind)
        if call is not None:
            if call not in self.tool_calls:
                if len(self.tool_calls) >= RECENT_TOOL_CALLS:
                    del self.tool_calls[next(iter(self.tool_calls))]
                self.tool_calls[call] = ToolTraceCall(call)
            self.tool_calls[call].observe(row, self.gaps)
        self.kinds[kind] += 1
        self.seq = number
        self.closed = kind == "run.closed"
        if self.closed:
            if self.gaps != row.get("dropped"):
                raise ValueError("trace drop count disagrees with sequence gaps")
            if "exit_code" in row:
                code = row["exit_code"]
                if type(code) is not int or not 0 <= code <= 255:
                    raise ValueError("invalid trace exit code")
                self.exit_code = code

    def snapshot(self) -> dict:
        attempt_report = self.provider_projection.result() if self.schema in _ATTEMPT_SCHEMAS else {}
        for attempt in attempt_report.get("provider_attempts", ()):
            if phase := self.darwin_phases.get(attempt["attempt"]):
                attempt["darwin_phase"] = phase
        orphans = self.transport_projection.attach(attempt_report["provider_attempts"]) if self.schema == _HTTP_SCHEMA else []
        return {
            "schema": self.schema,
            "run": self.run_id,
            **({"turn_id": self.turn_id} if self.turn_id else {}),
            **({"worker": self.worker.copy()} if self.worker else {}),
            **({"workflow_model": self.workflow_model.copy()} if self.workflow_model else {}),
            **({"darwin_timeline": self.darwin_timeline.snapshot()} if self.darwin_timeline is not None else {}),
            **(
                {
                    "council_id": self.council_id,
                    "outcomes": dict(self.outcomes),
                    "participants": [self.participants[key].copy() for key in sorted(self.participants)],
                }
                if self.council_id
                else {}
            ),
            "closed": self.closed,
            **({"exit_code": self.exit_code} if self.exit_code is not None else {}),
            "missing_events": self.gaps,
            "counts": dict(self.kinds),
            **({"effect_links": list(self.effect_links.values())} if self.effect_links else {}),
            **({"tool_calls": [item.snapshot() for item in self.tool_calls.values()]} if self.tool_calls else {}),
            **({"accounting": self.accounting.snapshot()} if self.kinds[ACCOUNTING_LOOKUP] else {}),
            **attempt_report,
            **({"http_bodies": self.retention} if self.retention else {}),
            **({"unlinked_http_attempts": orphans} if orphans else {}),
            **({"context_comparison": True} if self.context_comparison else {}),
            **({"draft_context_tracked": True} if self.draft_context_tracked else {}),
            **({"history_bindings": [{"attempt": key, "ancestry": value} for key, value in self.history_bindings.items()]}
               if self.history_bindings else {}),
            **({ACTIVE_BINDINGS: [{"attempt": key, "ancestry": value} for key, value in self.active_history_bindings.items()]}
               if self.active_history_bindings else {}),
            **({LOCAL_BINDINGS: [{"attempt": key, "ancestry": value} for key, value in self.local_history_bindings.items()]}
               if self.local_history_bindings else {}),
            **{
                f"{source}_bindings": [{"attempt": attempt, "journal_seq": at} for attempt, at in bindings.items()]
                for source, bindings in self.context_bindings.items() if bindings
            },
        }


class TracePrefix:
    """Accumulate the complete source records accepted into a trace view."""

    def __init__(self):
        self.extent = 0
        self._digest = sha256()

    def add(self, line):
        self.extent += len(line)
        self._digest.update(line)

    def checkpoint(self) -> tuple[int, str]:
        return self.extent, self._digest.hexdigest()


def inspect_trace(
    path: Path | BinaryIO,
    *,
    include_context: bool = False,
    on_record: Callable[[dict], None] | None = None,
    extent: int | None = None,
    prefix: TracePrefix | None = None,
    local_replies: bool = False,
) -> dict:
    """Summarize a partial or closed run without echoing untrusted file contents."""
    projection = TraceProjection(include_context=include_context)
    adoptions = None
    if local_replies:
        from wairu.sessions.trace_adoption import TraceAdoptions

        adoptions = TraceAdoptions()
    with (path.open("rb") if isinstance(path, Path) else nullcontext(path)) as stream:
        while extent is None or extent > 0:
            bound = _RECORD_LIMIT + 1 if extent is None else min(extent, _RECORD_LIMIT + 1)
            if not (line := stream.readline(bound)):
                break
            if extent is not None:
                extent -= len(line)
            row = projection.accept_line(line)
            if row is None:
                break
            if prefix is not None:
                prefix.add(line)
            if on_record is not None:
                on_record(row)
            if adoptions is not None:
                adoptions.observe(row)
        report = projection.snapshot()
        return adoptions.augment(report, os.fstat(stream.fileno())) if adoptions is not None else report


def inspect_context_diff(path: Path, left: str, right: str, *, against: Path | None = None) -> dict:
    report = inspect_trace(path, include_context=True)
    other = inspect_trace(against, include_context=True) if against is not None else None
    return compare_contexts(report, left, right, against=other)


def inspect_context_progression(path: Path | BinaryIO, *, extent: int | None = None, local_replies: bool = False) -> dict:
    from wairu.sessions.trace_context import context_progression

    return context_progression(inspect_trace(path, extent=extent, include_context=True, local_replies=local_replies))


def format_trace(summary: dict) -> str:
    from wairu.sessions.recorded_provider import format_native_input
    from wairu.sessions.trace_adoption import format_reply_adoption

    state = "closed" if summary["closed"] else "open or interrupted"
    lines = [f"Trace {state} · {summary['missing_events']} missing file events"]
    if "exit_code" in summary:
        lines[0] += f" · exit {summary['exit_code']}"
    if workflow := summary.get("workflow_model"):
        lines.append(f"Workflow {workflow['workflow']} · step {workflow['step']} · "
                     f"approval #{workflow['approval_sequence']} · start #{workflow['start_sequence']}")
    if retention := summary.get("http_bodies"):
        expiry = datetime.fromtimestamp(retention["expires_at"], UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines.append(f"Private HTTP body retention requested · expires {expiry}")
    if turn_id := summary.get("turn_id"):
        if worker := summary.get("worker"):
            lines.append(f"Swarm {worker['batch']} · member {worker['member']} · origin {worker['origin']} · "
                         f"iteration {worker['iteration']} · generation {worker['generation']}")
        else:
            lines.append(f"Recorded turn {turn_id}")
        if summary["counts"].get("turn.replayed"):
            lines.append("Reopened the saved answer.")
        if summary["counts"].get("turn.suspended"):
            lines.append("Turn suspended. Inspect the recorded turn for details.")
        if count := summary["counts"].get(ACCOUNTING_PENDING):
            lines.append(format_accounting_handoffs(count))
    if timeline := summary.get("darwin_timeline"):
        lines.append(format_darwin_timeline(timeline))
    if accounting := summary.get("accounting"):
        lines.append(format_accounting(accounting))
    lines.extend(format_reply_adoption(reply) for reply in summary.get("earlier_reply_adoptions", ()))
    instructions = {binding["attempt"]: binding["journal_seq"] for binding in summary.get("instruction_bindings", ())}
    pressure = {binding["attempt"]: binding["journal_seq"] for binding in summary.get("pressure_bindings", ())}
    retries = {binding["attempt"]: binding["journal_seq"] for binding in summary.get("context_retry_bindings", ())}
    ancestry = {binding["attempt"]: binding["ancestry"]
                for field in ("history_bindings", LOCAL_BINDINGS) for binding in summary.get(field, ())}
    active_ancestry = {binding["attempt"]: binding["ancestry"] for binding in summary.get(ACTIVE_BINDINGS, ())}
    for number, attempt in enumerate(summary.get("provider_attempts", ()), 1):
        if role := attempt.get("participant"):
            position = f" {attempt['seat']}" if role == "seat" else ""
            host = f"Round {attempt['round']} · {role}{position} · attempt {attempt['attempt']}"
        else:
            host = f"Model call {attempt['attempt']}"
            if phase := attempt.get("darwin_phase"):
                host += f" · Darwin {phase}"
        if summary.get("context_comparison") or "http" in attempt:
            host = f"Attempt {number} · {host}"
        instance = attempt["configured_instance"] or attempt["provider"] or "unknown provider"
        target = f"{instance}/{attempt['model']}" if attempt["model"] else instance
        timing = f" · {attempt['duration_ns'] / 1_000_000:.1f} ms" if attempt["duration_ns"] is not None else ""
        lines.append(f"{host} · route {attempt['route_ordinal']} · {target} · {attempt['outcome']}{timing}")
        if adoption := attempt.get("reply_adoption"):
            lines.append(f"  {format_reply_adoption(adoption)}")
        if at := instructions.get(attempt["attempt"]):
            lines.append(f"  Workspace instructions · journal sequence {at}")
        if at := pressure.get(attempt["attempt"]):
            lines.append(f"  Context pressure · journal sequence {at}")
        if at := retries.get(attempt["attempt"]):
            lines.append(f"  Context retry · journal sequence {at}")
        if history := ancestry.get(attempt["attempt"]):
            lines.append(f"  History ancestry · {history['coverage']} · trace ancestry FILE {number}")
        if active := active_ancestry.get(attempt["attempt"]):
            lines.append(f"  Active history ancestry · {active['coverage']} · trace ancestry FILE {number}")
        if attempt.get("council_inputs_available"):
            lines.append(f"  Council inputs · trace inputs FILE {number}")
        if http := attempt.get("http"):
            state = http["status"].replace("_", " ")
            lines.append(f"  HTTP observation · {state} · {len(http['exchanges'])} exchanges · trace http FILE {number}")
        details = []
        if reported := attempt.get("reported_model"):
            if reported != attempt["model"]:
                details.append(f"served {reported}")
        if status := format_provider_status(attempt):
            details.append(status)
        if failure := attempt.get("transport_failure"):
            details.append(format_route_transport_failure(failure, connection_scope=attempt.get(CONNECTION_SCOPE_FIELD)))
        for key, label in (
            ("messages", "messages"), ("tools", "tools"), ("prompt_tokens", "reported input tokens"),
            ("cached_prompt_tokens", "reported cached input tokens"), ("completion_tokens", "reported output tokens"),
        ):
            if key in attempt:
                details.append(f"{attempt[key]} {label}")
        if details:
            lines.append("  " + " · ".join(details))
        if native := format_native_input(attempt.get("native_input")):
            lines.append(f"  Prepared wire input · {native}")
        if "required_input_tokens" in attempt:
            label = {
                "history_handoff": "History handoff", "request_guidance": "Workspace guidance",
                "chat_request": "Chat request",
            }.get(attempt.get("required_context_source"), "Required feedback")
            lines.append(f"  {label} preflight · {attempt['required_input_tokens']} input tokens "
                         f"required · {attempt['available_input_tokens']} available")
        if summary.get("context_comparison"):
            if manifest := attempt.get("context"):
                lines.append(f"  Prepared context · {manifest['messages']['observed']} messages and "
                             f"{manifest['tools']['observed']} tools observed")
                if preparation := manifest.get("preparation"):
                    lines.extend(f"  {change}" for change in format_preparation_changes(preparation))
            else:
                lines.append("  Prepared context unavailable")
    capture = summary.get("provider_capture")
    if capture is None:
        lines.append("This trace predates provider observations.")
    else:
        if capture["missing_observations"]:
            lines.append(f"{capture['missing_observations']} missing provider observations")
        if capture["unavailable_calls"]:
            lines.append(f"Provider observation unavailable for {len(capture['unavailable_calls'])} calls")
        if not summary["provider_attempts"] and not capture["unavailable_calls"]:
            lines.append("No provider attempts recorded.")
    lines.extend(describe_effect_link(link) for link in summary.get("effect_links", ()))
    if calls := summary.get("tool_calls"):
        lines.append("Recent tool calls · use trace explain FILE CALL for receipts")
        lines.extend("  " + " · ".join([describe_tool_call(call), *tool_call_timings(call)]) for call in calls[-20:])
    return "\n".join(lines)


def inspect_trace_command(args: str, *, conversation=None) -> str:
    from wairu.sessions.trace_council_inputs import (
        format_council_inputs,
        inspect_council_inputs,
        inspect_local_council_inputs,
    )
    from wairu.sessions.trace_export import format_trace_report, read_trace_report

    parts = shlex.split(args)
    if parts[:1] == ["metrics"]:
        from wairu.sessions.trace_metrics import trace_metrics_command

        return trace_metrics_command(parts[1:], conversation=conversation)
    if parts[:1] == ["timing"]:
        from wairu.sessions.trace_timing import format_trace_timing, inspect_trace_timing

        if len(parts) != 2:
            raise ValueError("Use /trace timing FILE")
        return format_trace_timing(inspect_trace_timing(Path(parts[1]).expanduser()))
    if parts[:1] == ["context"]:
        from wairu.sessions.trace_context import format_context_progression

        if len(parts) != 2:
            raise ValueError("Use /trace context FILE")
        return format_context_progression(inspect_context_progression(Path(parts[1]).expanduser()))
    if parts[:1] == ["explain"]:
        from wairu.sessions.trace_explain import explain_trace_call, format_trace_explanation

        if len(parts) not in (2, 3):
            raise ValueError("Use /trace explain FILE [CALL]")
        return format_trace_explanation(explain_trace_call(*parts[1:]))
    if parts[:1] == ["loops"]:
        from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

        if len(parts) == 1:
            report = inspect_trace_loops(conversation=conversation)
        elif len(parts) == 2 and not parts[1].startswith("--"):
            report = inspect_trace_loops(path=parts[1])
        elif len(parts) == 3 and parts[1] == "--turn":
            report = inspect_trace_loops(turn_id=parts[2])
        else:
            raise ValueError("Use /trace loops [FILE | --turn TURN_ID]")
        return format_trace_loops(report)
    if parts and parts[0] in ("find", "queries"):
        from wairu.sessions.trace_find import trace_find_command

        return trace_find_command(parts, conversation=conversation)
    if parts and parts[0] in ("note", "notes", "checkpoint"):
        from wairu.sessions.trace_notes import trace_note_command

        return trace_note_command(parts)
    if not parts or parts[:1] == ["timeline"]:
        from wairu.sessions.trace_timeline import format_timeline, inspect_trace_timeline_command

        return format_timeline(inspect_trace_timeline_command(parts[1:], conversation=conversation))
    if parts and parts[0] in ("diff", "wire-diff"):
        action = parts[0]
        match parts:
            case [_, path, left, right]:
                against = None
            case [_, path, left, right, "--against", target]:
                against = Path(target).expanduser()
            case _:
                if action == "diff":
                    raise ValueError("Use /trace diff FILE LEFT RIGHT [--against OTHER_FILE]")
                from wairu.sessions.trace_wire_diff import WIRE_DIFF_USAGE

                raise ValueError(WIRE_DIFF_USAGE)
        if action == "wire-diff":
            from wairu.sessions.trace_wire_diff import format_wire_diff, inspect_wire_diff

            return format_wire_diff(inspect_wire_diff(Path(path).expanduser(), left, right, against=against))
        return format_context_diff(inspect_context_diff(Path(path).expanduser(), left, right, against=against))
    if parts[:1] == ["retention"]:
        from wairu.sessions.trace_bodies import format_http_retention, inspect_http_retention

        if len(parts) not in (2, 3):
            raise ValueError("Use /trace retention FILE [ATTEMPT]")
        _, path, *selected = parts
        return format_http_retention(inspect_http_retention(Path(path).expanduser(), *selected))
    if parts[:1] == ["wire-size"]:
        from wairu.sessions.trace_wire_size import WIRE_SIZE_USAGE, format_wire_size, inspect_wire_size

        if len(parts) != 3:
            raise ValueError(WIRE_SIZE_USAGE)
        return format_wire_size(inspect_wire_size(Path(parts[1]).expanduser(), parts[2]))
    if parts[:1] == ["wire-tools"]:
        from wairu.sessions.trace_wire_diff import (
            WIRE_TOOLS_USAGE,
            format_wire_tools,
            inspect_wire_tools,
        )

        if len(parts) != 3:
            raise ValueError(WIRE_TOOLS_USAGE)
        return format_wire_tools(inspect_wire_tools(Path(parts[1]).expanduser(), parts[2]))
    if parts[:1] == ["wire-response"]:
        from wairu.sessions.trace_wire_response import (
            WIRE_RESPONSE_USAGE,
            format_wire_response,
            inspect_wire_response,
        )

        if len(parts) != 3 and (len(parts) != 4 or parts[3] != "--host"):
            raise ValueError(WIRE_RESPONSE_USAGE)
        return format_wire_response(inspect_wire_response(Path(parts[1]).expanduser(), parts[2], host=len(parts) == 4))
    if parts[:1] == ["generation"]:
        from wairu.sessions.trace_generation import format_generation, inspect_generation

        if len(parts) != 3:
            raise ValueError("Use /trace generation FILE ATTEMPT.EXCHANGE to inspect retained generation evidence.")
        return format_generation(inspect_generation(Path(parts[1]).expanduser(), parts[2]))
    if parts[:1] == ["tools"]:
        from wairu.sessions.trace_tools import format_tool_surfaces, inspect_tool_surfaces

        if len(parts) not in (2, 3):
            raise ValueError("Use /trace tools FILE [ATTEMPT]")
        _, path, *selected = parts
        report = read_trace_report(Path(path).expanduser(), include_context=True)
        return format_tool_surfaces(inspect_tool_surfaces(report, selected[0] if selected else None))
    if len(parts) == 3 and parts[0] == "ancestry":
        _, path, attempt = parts
        return format_ancestry(inspect_ancestry(inspect_trace(Path(path).expanduser(), include_context=True), attempt))
    if parts[:1] == ["inputs"]:
        if len(parts) != 3 and (len(parts) != 4 or parts[3] != "--sources"):
            raise ValueError("Use /trace inputs FILE ATTEMPT [--sources]")
        _, path, attempt, *flags = parts
        inspect_inputs = inspect_local_council_inputs if flags else inspect_council_inputs
        return format_council_inputs(inspect_inputs(inspect_trace(Path(path).expanduser(), include_context=True), attempt))
    if len(parts) == 3 and parts[0] == "http":
        _, path, attempt = parts
        return format_http(inspect_http(inspect_trace(Path(path).expanduser()), attempt))
    if len(parts) == 3 and parts[0] == "effect":
        _, path, sequence = parts
        return format_effect_link(inspect_local_effect(read_trace_report(Path(path).expanduser()), sequence))
    if len(parts) == 5 and parts[0] == "body":
        _, path, attempt, exchange, direction = parts
        if not exchange.isascii() or not exchange.isdecimal() or len(exchange) > 2:
            raise ValueError("Choose an HTTP exchange number from the trace")
        result = inspect_http_body(Path(path).expanduser(), attempt, int(exchange), direction)
        state = result["state"].replace("_", " ")
        size = f" · {result['retained']} retained bytes" if "retained" in result else ""
        activity = " · body writer active" if result.get("writer_active") else ""
        return f"HTTP {direction} body · attempt {result['attempt']} · exchange {exchange} · {state}{size}{activity}"
    if len(parts) != 1:
        raise ValueError("Usage: /trace FILE, /trace timing FILE, /trace context FILE, "
                         "/trace diff FILE LEFT RIGHT [--against OTHER_FILE], "
                         "/trace tools FILE [ATTEMPT], "
                         "/trace {ancestry,inputs,http} FILE ATTEMPT, "
                         "/trace effect FILE JOURNAL_SEQUENCE, /trace timeline FILE [FILE ...], "
                         "or /trace body FILE ATTEMPT EXCHANGE DIRECTION")
    return format_trace_report(read_trace_report(Path(parts[0]).expanduser()))
