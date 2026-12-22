# src/wairu/sessions/darwin_stream.py
"""
Streaming Darwin adapter (F4): drive llmcore's cognitive-cycle streaming
surface and normalize its per-iteration updates for Wairu consumers.

llmcore exposes two streaming entry points:

* ``EnhancedSingleAgent.run_streaming()`` — the documented surface, but it
  always builds a **fresh** ``EnhancedAgentState`` internally, which breaks
  Wairu's resume and approve-and-retry flows (both continue an existing
  state across stream segments).
* ``CognitiveCycle.run_streaming()`` — the layer ``run_streaming()`` wraps;
  it accepts a caller-owned ``agent_state``.

This module drives the cycle directly, replicating the thin setup that
``EnhancedSingleAgent.run()``/``run_streaming()`` perform (default persona
and goal/session/context stamping) via
:func:`prepare_streaming_state`, and converts each yielded update object
(``IterationUpdate`` or ``StreamingIterationResult`` — both attribute
spellings are handled) into one plain dict via
:func:`normalize_streaming_update`.

Consumers:

* :meth:`wairu.sessions.manager.AutonomousSession.run_darwin_streaming`
  wraps :func:`stream_cognitive_updates` with Wairu bookkeeping (iteration
  counters, correlation ids, ResourceMonitor accounting, pending-approval
  escalation).
* The REPL's complex-turn routing (``[wairu.darwin] repl_routing``) drives
  it directly with a per-turn state.

Everything degrades gracefully: a manager without the streaming surface
reports :func:`streaming_available` ``False`` and callers keep the bounded
``run(max_iterations=1)`` path.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from contextlib import aclosing, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from inspect import isawaitable
from math import fsum
from secrets import token_bytes
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, Optional

from wairu.sessions.darwin_attempts import (
    ATTEMPT_CHECKPOINT_FAILED,
    attempt_budget_cost,
    attempt_has_token_counts,
    attempt_total_tokens,
)
from wairu.sessions.darwin_native_timing import NATIVE_STREAM_TIMING, NativeDecisionTiming
from wairu.sessions.darwin_response import reply_choice
from wairu.sessions.hooks import HookRunner, check_pre_tool_hook, observe_post_tool_hook
from wairu.sessions.tool_outcomes import (
    SWARM_BATCH_LIMIT_CODE,
    format_nested_tool_argument_contract,
    format_tool_argument_contract,
    format_tool_proposal_issue,
    shell_detached,
    shell_exit_label,
    shell_result_summary,
    tool_error_summary,
    tool_outcome_ok,
)
from wairu.sessions.trace_provider import NATIVE_INPUT_PHASE, provider_fields
from wairu.sessions.usage import UsageRoute, UsageTally, nonnegative_usd

if TYPE_CHECKING:
    from llmcore.agents.cognitive.models import ActResumeCheckpoint, NativeDecisionCheckpoint, ObserveResumeCheckpoint

    from wairu.sessions.darwin_approval import DarwinApprovalRecorder
    from wairu.sessions.darwin_attempts import FlyDarwinAttempts
    from wairu.sessions.darwin_check import DarwinCompletionCheck
    from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
    from wairu.sessions.darwin_findings import DarwinFindings
    from wairu.sessions.darwin_questions import DarwinQuestions
    from wairu.sessions.darwin_read_observation import DarwinReadObservation
    from wairu.sessions.darwin_recording import DarwinRecording
    from wairu.sessions.darwin_source_history import DarwinSourceHistory
    from wairu.sessions.darwin_steering import DarwinSteering
    from wairu.sessions.darwin_swarm_reports import DarwinSwarmReports
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.mutation_preview import MutationPreview
    from wairu.sessions.trace import TraceRecorder

logger = logging.getLogger(__name__)

_usage_observer: ContextVar["DarwinUsage | None"] = ContextVar("darwin_usage_observer", default=None)
_workspace_state: ContextVar[Any | None] = ContextVar("darwin_workspace_state", default=None)


@dataclass
class _HostToolCall:
    name: str
    trace: TraceRecorder | None
    succeeded: bool = False
    effect_started: bool = False
    settled: bool = False
    ref: int | None = None
    source_read: bool = False
    plain_source: dict | None = None
    read_post_hook: Callable | None = None

    def event(self, kind: str, *, hook=None, argument_issue=None) -> None:
        if self.trace is not None and self.ref is not None:
            fields = {"hook": hook} if hook is not None else {}
            if argument_issue is not None:
                fields["argument_issue"] = argument_issue
            self.trace.tool_event(kind, self.ref, **fields)


# The installed ToolManager stringifies results. Carry the host outcome
# beside its transport result for the duration of this invocation.
_host_tool_outcome: ContextVar[_HostToolCall | None] = ContextVar("darwin_host_tool_outcome", default=None)


def current_darwin_tool_link(turn_id: str) -> dict | None:
    if (call := _host_tool_outcome.get()) and call.trace is not None and call.ref is not None:
        return call.trace.darwin_tool_link(turn_id, call.ref)
    return None


#: W4 — the approval strategy contract of :func:`build_darwin_tool_handler`.
#: Invoked ONLY for ``requires_approval`` tools, with the exact call about
#: to execute; it RETURNS to approve and RAISES ``PermissionError`` (with the
#: path's own message) to deny — the three hosts preserve their historical
#: behaviors through it:
#:
#: * fly: an exact one-use grant or programmatic pre-approval passes. Other
#:   proposals go to the escalation UI ("requires Wairu approval before execution").
#: * REPL: interactive prompt (with the F3 diff-preview ApprovalContext);
#:   a "no" raises ("denied by user").
#: * headless: the declarative approval policy decides; a denial raises
#:   ("denied by approval policy").
ApprovalStrategy = Callable[[Any, dict[str, Any]], Awaitable["MutationPreview | None"]]

DARWIN_INTERRUPTED_MESSAGE = (
    "Darwin stopped before returning an answer. Check for effects from this turn before retrying."
)
DEFAULT_NATIVE_DECISION_STREAM_BYTES = 2 * 1024 * 1024


# ---------------------------------------------------------------------------
# Surface discovery
# ---------------------------------------------------------------------------


def cognitive_cycle_of(manager: Any) -> Optional[Any]:
    """Return the manager's ``single_agent.cognitive_cycle``, or ``None``."""
    single_agent = getattr(manager, "single_agent", None)
    if single_agent is None:
        return None
    return getattr(single_agent, "cognitive_cycle", None)


def streaming_available(manager: Any) -> bool:
    """Whether ``manager`` exposes the cognitive-cycle streaming surface."""
    cycle = cognitive_cycle_of(manager)
    return cycle is not None and callable(getattr(cycle, "run_streaming", None))


HEADLESS_NATIVE_PROMPT = "headless_native_decision_prompt"


def headless_native_prompt(config: dict) -> bool | None:
    from llmcore.config.agents_config import AgentsConfig

    inventory = getattr(AgentsConfig(), "tool_inventory", None)
    supported = type(getattr(inventory, "native_decision_prompt", None)) is bool
    enabled = config.get(HEADLESS_NATIVE_PROMPT, supported)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{HEADLESS_NATIVE_PROMPT} must be a boolean.")
    if enabled and not supported:
        raise ValueError("The installed llmcore cannot select the native Darwin decision prompt.")
    return enabled if supported else None


def reflection_context_enabled(config, *, supported: bool, scope: str = "wairu.darwin") -> bool:
    enabled = config.get("reflect_initial_context", supported)
    if type(enabled) is not bool:
        raise ValueError(f"[{scope}].reflect_initial_context must be a boolean.")
    if enabled and not supported:
        raise ValueError("The installed llmcore cannot include admitted run context in Darwin reflection.")
    return enabled


class _DarwinDirectRoute:
    """Bind the cycle's model phases to one validated provider and model."""

    def __init__(self, provider_manager: Any, provider: str, model: str, effort: str | None, listed_effort: bool):
        self._manager = provider_manager
        self._provider = provider_manager.get_provider(provider)
        self._model = model
        self._options: dict[str, Any] = {}
        self._sampling = True
        if effort is not None:
            from wairu.repl.route_picker import provider_effort_options

            self._options = provider_effort_options(self._provider, model, effort, listed_effort=listed_effort)
            supported = self._provider.get_supported_parameters(model)
            if not self._options.keys() <= supported.keys():
                raise ValueError("The selected Darwin route cannot send this reasoning effort.")
            self._sampling = "temperature" in supported

    def get_provider(self, name: str | None = None) -> Any:
        if name is not None and self._manager.get_provider(name) is not self._provider:
            raise ValueError("Darwin attempted to change the selected provider.")
        return self._provider

    async def chat_completion_with_retry(self, provider: Any, *, model: str | None = None, **kwargs: Any) -> Any:
        if provider is not self._provider or model != self._model:
            raise ValueError("Darwin attempted to change the selected model route.")
        if not self._sampling:
            kwargs.pop("temperature", None)
        return await self._manager.chat_completion_with_retry(provider, model=model, **{**kwargs, **self._options})


class DarwinStop(BaseException):
    """Unwind to Wairu without being treated as a failed model call by llmcore."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def supports_native_decision_stream(client: Any, provider: Any, model: str) -> bool:
    # Use llmcore's adapter/endpoint check, including provider-specific aliases.
    can_seal = getattr(client, "_can_seal_native_stream", None)
    return callable(can_seal) and can_seal(provider, model)


async def _collect_native_decision(provider: Any, stream: AsyncIterator, observation: Any, byte_limit: int,
                                   *, guarded=False, progress=None, timing=None) -> dict:
    """Drain and verify a native stream before exposing a decision to Darwin."""
    from llmcore.routing.reservations import SpendError, reported_token_counts
    from llmcore.sessions.completion import NativeStreamEvidence, StreamCompletionUnconfirmed

    evidence = NativeStreamEvidence(
        allow_tools=True, allow_usage_trailer=getattr(provider, "supports_usage_trailer_replay", False) is True,
    )
    content: list[str] = []
    usage = None
    size = 0
    with observation.consume_stream() if observation is not None else nullcontext():
        try:
            async with aclosing(stream):
                async for chunk in stream:
                    if observation is not None:
                        observation.observe_chunk(chunk)
                    text = provider.extract_delta_content(chunk) or ""
                    counts = reported_token_counts(chunk)
                    evidence.observe(chunk, text, reported_usage=counts is not None)
                    if evidence.invalid:
                        raise StreamCompletionUnconfirmed("Invalid stream frame")
                    fragments = ()
                    if choices := chunk.get("choices"):
                        delta = choices[0].get("delta") or {}
                        if fragments := delta.get("tool_calls") or ():
                            size += len(json.dumps(fragments, ensure_ascii=False).encode("utf-8"))
                    size += len(text.encode("utf-8"))
                    if size > byte_limit:
                        raise StreamCompletionUnconfirmed("Native decision exceeds its byte limit")
                    if timing is not None:
                        timing.observe(text, fragments)
                    if progress is not None:
                        progress()
                    if text:
                        content.append(text)
                    if counts is not None:
                        usage = chunk["usage"]
            reason, calls = evidence.require_terminal()
            if reason == "length" or evidence.tool_rejection is not None:
                raise StreamCompletionUnconfirmed("Incomplete native decision")
        except Exception as exc:
            if guarded and isinstance(exc, SpendError):
                raise
            # An opened stream may have been billed. Unwind past the SDK's
            # normal model retries and require an explicit journal-bound resend.
            raise DarwinStop("native_stream_unconfirmed") from exc
    message = {"role": "assistant", "content": "".join(content)}
    if calls is not None:
        message["tool_calls"] = calls
    return {
        "id": evidence.response_id, "model": evidence.reported_model,
        "choices": [{"index": 0, "finish_reason": reason, "message": message}],
        **({"usage": usage} if usage is not None else {}),
    }


class _MeteredDarwinProvider:
    def __init__(self, provider: Any, usage: DarwinUsage, instance: str | None, request: Any, phase: str,
                 *, checkpoint_result: Callable[[Any], dict | Awaitable[dict]] | None = None):
        self._provider = provider
        self._usage = usage
        self._instance = instance
        self._phase = phase
        self._checkpoint_result = checkpoint_result
        self._native_input = None
        self._request = self._context_request(request) if usage.capture_native_input else request

    def _context_request(self, request):
        try:
            from llmcore.routing.context_manifest import AttemptContextPolicy
            from llmcore.routing.observations import ObservationRequest
        except ImportError:
            return request

        if not hasattr(AttemptContextPolicy, "capture_native_input"):
            return request
        if request is None:
            policy = AttemptContextPolicy(token_bytes(32), capture_manifest=False, capture_native_input=True)
            return ObservationRequest(self._observe_native_input, self._usage.parent_pool_name, policy)
        policy = request.context_policy or AttemptContextPolicy(token_bytes(32), capture_manifest=False)
        observe = request.observer

        def observe_with_context(event):
            self._observe_native_input(event)
            return observe(event)

        return ObservationRequest(observe_with_context, request.pool, replace(policy, capture_native_input=True))

    def _observe_native_input(self, event):
        if event.phase == NATIVE_INPUT_PHASE:
            self._native_input = provider_fields(event)["native_input"]

    def _single_exchange_input(self):
        observation = self._request.latest if self._request is not None else None
        capture = observation.http_capture if observation is not None else None
        # A multi-exchange measurement cannot be joined to this saved reply by ordinal alone.
        return self._native_input if capture is not None and capture.exchanges == 1 else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._provider, name)

    def _input_options(self, adapter, instance, model, wire, *, output_limit=None, history=False, prior=None):
        limit = self._usage.max_phase_input_tokens
        if not (limit or history or prior):
            return {}
        from llmcore.context.recovery import ContextRecovery, supports_recovery_dispatch
        from llmcore.models import ContextPreparationDetails

        if not instance or not supports_recovery_dispatch(adapter, model, stream=bool(wire.get("stream"))):
            if not (limit or prior):
                return {}
            raise DarwinStop("limits_unavailable", "This route cannot enforce a native Darwin input limit.")
        window, known = adapter.describe_max_context_length(model)
        if output_limit is None:
            output_limit = next((wire[key] for key in ("max_completion_tokens", "max_tokens", "max_output_tokens")
                                 if type(wire.get(key)) is int and wire[key] > 0), 0)
        return {
            "context_recovery": ContextRecovery(max_input_tokens=limit or None, retry_after=prior),
            "observed_context": ContextPreparationDetails(
                max_tokens_for_model=window, max_context_length=window,
                max_context_length_source="provider" if known else "default",
                reserved_response_tokens=output_limit,
            ),
        }

    def _stop_on_input_refusal(self, exc):
        if refusal := self._usage.input_refusal(exc):
            from wairu.sessions.darwin_attempts import format_input_refusal

            raise DarwinStop("context_input_limit", format_input_refusal(refusal)) from exc

    async def chat_completion(self, *, model: str, **kwargs: Any) -> Any:
        self._native_input = None
        steering = self._usage.steering
        if steering is not None and self._phase == "plan":
            replay = steering.replay_plan(self._provider, model, kwargs, _workspace_state.get(), instance=self._instance)
            if replay is not None:
                return replay
        native_budget = self._usage.native_decision_stream_bytes if (
            self._phase == "think" and kwargs.get("stream", False) is False and kwargs.get("tools")
        ) else None
        wire_kwargs = kwargs
        if native_budget is not None:
            options = getattr(self._provider, "stream_receipt_options", None)
            pooled = self._usage.parent_spend is not None and self._usage.parent_spend.pool is not None
            wire_kwargs = {**kwargs, **(options() if not pooled and callable(options) else {}), "stream": True}
        if self._usage.parent_spend is not None:
            try:
                return await self._guarded_chat(model, kwargs, wire_kwargs, native_budget)
            except Exception as exc:
                raise DarwinStop(ATTEMPT_CHECKPOINT_FAILED, "Could not record the guarded Darwin phase.") from exc
        history = self._usage.history_retry
        if history is None:
            return await self._direct_phase(model, kwargs, wire_kwargs, native_budget)

        from llmcore.context.recovery import ContextRequestRejected, ContextRetryRefused

        prior = history.pending
        if prior is None:
            try:
                return await self._direct_phase(
                    model, kwargs, wire_kwargs, native_budget, history=history if history.enabled(self._phase) else None,
                )
            except ContextRequestRejected:
                prior = history.pending
                if prior is None:
                    raise
        shorter = history.shorter(wire_kwargs, self._phase) if self._phase == prior["phase"] else None
        if shorter is None:
            raise DarwinStop("history_retry_changed", "The saved shorter Darwin request cannot be rebuilt. Review the turn.")
        self._native_input = None
        try:
            return await self._direct_phase(model, kwargs, shorter, native_budget, prior=prior)
        except (ContextRequestRejected, ContextRetryRefused) as exc:
            raise DarwinStop("history_retry_refused") from exc
        except Exception as exc:
            raise DarwinStop("history_retry_failed", "The shorter Darwin request did not settle. Review its attempt.") from exc

    async def _direct_phase(self, model, kwargs, wire_kwargs, native_budget, *, history=None, prior=None):
        from wairu.sessions.darwin_history_retry import (
            HISTORY_RETRY,
            SYNTHESIS_REPLY,
            history_retry_binding,
            rejection_receipt,
        )

        steering = self._usage.steering
        input_options = self._input_options(
            self._provider, self._instance, model, wire_kwargs,
            history=history is not None and history.shorter(wire_kwargs, self._phase) is not None,
            prior=rejection_receipt(prior["rejection"]) if prior else None,
        )
        provider_name = self._provider.get_name()
        if input_options:
            from llmcore.providers.base import adapter_name

            provider_name = adapter_name(self._provider)
        self._usage.admit_model_attempt()
        checkpoint = self._usage.fly_attempts
        exact_resend = steering is not None and steering.matching_resend_pending
        route = provider_name, self._instance, model
        number = None
        if checkpoint is not None:
            trace = self._usage.trace
            link = trace.darwin_request_link(self._request) if trace is not None and self._request is not None else None
            if steering is not None:
                state = _workspace_state.get()
                current = state.current_iteration if state is not None else None
                number, wire_kwargs = await steering.begin(
                    checkpoint, provider_name, model, instance=self._instance,
                    phase=self._phase, trace=link, wire=wire_kwargs,
                    iteration=current.iteration_number if current is not None else None,
                    **({"history_retry": prior} if prior is not None else {}),
                )
            else:
                binding = history_retry_binding(prior, route, self._phase, wire_kwargs) if prior else None
                number = await checkpoint.begin(provider_name, model, instance=self._instance,
                                                phase=self._phase, **({"extra": binding} if binding else {}),
                                                **({"trace": link} if link is not None else {}))
        started = monotonic_ns()
        response = None
        failure = None
        history_refusal = None
        timing = None
        async with self._usage.live_phase(number) as progress:
            try:
                if self._request is None and not input_options:
                    reply = await self._provider.chat_completion(model=model, **wire_kwargs)
                else:
                    from llmcore.routing.scheduling import call_provider

                    reply = await call_provider(
                        self._provider, schedule=None, model=model, instance=self._instance,
                        observations=self._request, **input_options, **wire_kwargs,
                    )
                if native_budget is None:
                    response = reply
                else:
                    timing = NativeDecisionTiming(started)
                    response = await _collect_native_decision(
                        self._provider, reply, self._request.latest if self._request is not None else None,
                        native_budget, progress=progress, timing=timing,
                    )
                if self._phase in {"think", "think.activity", "finalize"} and isinstance(response, dict):
                    self._usage.answer_truncated = reply_choice(response).get("finish_reason") == "length"
                return response
            except BaseException as exc:
                failure = exc
                if history is not None and not exact_resend:
                    history_refusal = history.refusal(number, route, self._phase, wire_kwargs, exc)
                if history_refusal is None:
                    self._stop_on_input_refusal(exc)
                if exact_resend and isinstance(exc, Exception):
                    raise DarwinStop("provider_resend_failed") from exc
                raise
            finally:
                require_resend = False
                try:
                    record = self._usage.observe(provider_name, model, response, instance=self._instance,
                                                 phase=self._phase.replace(".", "_"), elapsed_ns=monotonic_ns() - started, failure=failure,
                                                 has_tool_schemas=bool(kwargs.get("tools")),
                                                 usage_currency=getattr(self._provider, "usage_cost_currency", None))
                    if checkpoint is not None and checkpoint.recorded_turn:
                        from llmcore import exceptions

                        from wairu.sessions.darwin_attempts import ambiguous_darwin_provider_failure

                        if ambiguous_darwin_provider_failure(record.get("failure")):
                            if isinstance(failure, getattr(exceptions, "ProviderRequestNotSent", ())):
                                record["request_not_sent"] = True
                            else:
                                record["outcome"] = "unconfirmed"
                                require_resend = isinstance(failure, Exception) and not exact_resend and prior is None
                    if timing is not None:
                        record[NATIVE_STREAM_TIMING] = timing.receipt(confirmed=response is not None and failure is None)
                    if self._native_input is not None:
                        record["native_input"] = self._native_input
                    if checkpoint is not None:
                        extra = {}
                        if history_refusal is not None:
                            extra[HISTORY_RETRY] = history_refusal
                            if self._phase == "finalize":
                                extra.update(self._usage.synthesis_checkpoint())
                        if response is not None and failure is None:
                            if self._checkpoint_result is not None:
                                settled = self._checkpoint_result(response)
                                if isawaitable(settled):
                                    settled = await settled
                                extra.update(settled or {})
                            elif self._phase == "think" and kwargs.get("stream", False) is False:
                                extra.update(self._usage.checkpoint_think_reply(
                                    self._provider, model, response, number, native=bool(kwargs.get("tools")),
                                ) or {})
                            elif steering is not None and self._phase == "plan":
                                extra.update(steering.record_plan(
                                    number, self._provider, model, kwargs, response, _workspace_state.get(), instance=self._instance,
                                ) or {})
                            elif prior is not None and self._phase == "finalize":
                                if answer := self._usage.synthesis_answer(self._provider, response):
                                    extra[SYNTHESIS_REPLY] = {
                                        "attempt": number, "answer": answer, "truncated": self._usage.answer_truncated,
                                    }
                            extra.update(self._usage.decision_evidence_checkpoint(
                                number, self._phase, wire_kwargs, history_retry=prior is not None,
                            ))
                        guard = steering.finish_request(number, record["outcome"]) if steering is not None else None
                        await checkpoint.finish(number, record, extra=extra, **({"before_insert": guard} if guard else {}))
                        self._usage.checkpointed = len(self._usage.records)
                    await self._usage.save_attempts()
                except Exception as exc:
                    if checkpoint is not None:
                        raise DarwinStop(ATTEMPT_CHECKPOINT_FAILED, "Could not record the Darwin model attempt.") from exc
                    logger.debug("Darwin attempt accounting failed (%s)", type(exc).__name__)
                if require_resend:
                    raise DarwinStop("provider_reply_unconfirmed") from failure

    async def _guarded_chat(self, model, kwargs, wire, native_budget):
        while True:
            try:
                return await self._guarded_phase(model, kwargs, wire, native_budget)
            except DarwinStop as exc:
                if exc.reason != "steering_advanced_before_dispatch":
                    raise

    async def _guarded_phase(self, model, kwargs, wire, native_budget):
        from llmcore.providers.base import adapter_name

        spend, checkpoint = self._usage.parent_spend, self._usage.fly_attempts
        if wire.get("stream") and native_budget is None:
            raise DarwinStop("guarded_parent_changed", "The native phase has no verified stream consumer.")
        steering = self._usage.steering
        prepared = None
        if steering is not None:
            wire, prepared = await steering.prepare_guarded(self._phase, wire, spend.next_steering)
        state = _workspace_state.get()
        current = state.current_iteration if state is not None else None
        iteration = current.iteration_number if current is not None else 0
        coordinate = (adapter_name(self._provider), self._instance, model, self._phase, wire, iteration)
        binding, response, native_input, rejected, input_rejections = await spend.recover(*coordinate, steering=prepared)
        if binding is not None and not spend.already_completed(binding):
            selected_wire = (
                spend.offer_wire(binding["offer"], wire, binding["options"], phase=self._phase)
                if "offer" in binding else wire
            )
            await self._finish_guarded(checkpoint, binding, response, kwargs,
                                       recovering=True, native_input=native_input, coverage_wire=selected_wire)
        if response is not None:
            self._guarded_finish_reason(response, native_budget)
            return response

        started = checkpoint.started

        async def dispatch(offer=None, options=None):
            member = spend.binding(checkpoint.started + 1, *coordinate, offer=offer, options=options)
            selected_wire = spend.offer_wire(offer, wire, options, phase=self._phase) if offer is not None else wire
            return await self._dispatch_guarded(
                member, checkpoint, kwargs, selected_wire, native_budget, steering=prepared,
                bind_queued=checkpoint.started == started,
            )

        if spend.pool is None:
            response = await dispatch()
        else:
            spend.check_pool_retry()
            try:
                response = await spend.dispatch_pool(wire, dispatch, rejected=rejected, input_rejections=input_rejections)
            except Exception as exc:
                from llmcore.routing.reservations import pooled_fallback_error

                if pooled_fallback_error(exc) is not None:
                    spend.check_pool_retry()
                if spend.input_limit_failover and (refusal := self._usage.input_refusal(exc)):
                    await spend.stop_input_fallback(refusal)
                    self._stop_on_input_refusal(exc)
                self._stop_guarded_request(exc)
        self._guarded_finish_reason(response, native_budget)
        return response

    async def _dispatch_guarded(self, binding, checkpoint, kwargs, wire, native_budget, *, steering, bind_queued):
        from llmcore.routing.scheduling import call_provider

        from wairu.sessions.darwin_parent_spending import PARENT_ATTEMPT
        from wairu.sessions.darwin_steering import STEERING_BINDING
        from wairu.sessions.turn_steering import SteeringAdvanced, bind_steering

        self._native_input = None
        spend = self._usage.parent_spend
        provider, instance, model = spend.route(binding)
        adapter = spend.provider(instance)
        input_options = self._input_options(adapter, instance, model, wire, output_limit=spend.output_limit(binding))
        trace = self._usage.trace
        link = trace.darwin_request_link(self._request) if trace is not None and self._request is not None else None
        extra = {PARENT_ATTEMPT: binding}
        guard = None
        if steering is not None:
            number = binding["number"]
            extra[STEERING_BINDING] = steering.receipt(number, self._phase)
            if bind_queued and steering.queued is not None:
                guard = partial(bind_steering, receipts=self._usage.steering.writer, step=number, selected=steering.queued)
        self._usage.admit()
        self._usage.require_model_capacity()
        try:
            await checkpoint.begin(provider, model, instance=instance, phase=self._phase.replace(".", "_"), trace=link,
                                   extra=extra, before_insert=guard)
        except SteeringAdvanced as exc:
            # Replan without recording a provider failure or consuming an attempt.
            raise DarwinStop("steering_advanced_before_dispatch") from exc
        self._usage.note_model_attempt()
        started = monotonic_ns()
        failure = None
        response = None
        rejection = None
        timing = None
        async with self._usage.live_phase(binding["number"]) as progress:
            try:
                reply = await call_provider(adapter, schedule=spend.schedule, model=model, instance=instance,
                                            observations=self._request,
                                            guarded_attempt=spend.attempt(binding, read_native_input=self._single_exchange_input),
                                            **input_options, **wire)
                if native_budget is not None:
                    timing = NativeDecisionTiming(started)
                    await _collect_native_decision(
                        adapter, reply, self._request.latest if self._request is not None else None, native_budget,
                        guarded=True, progress=progress, timing=timing,
                    )
                response, _ = await spend.confirmed(binding, recover=False)
            except BaseException as exc:
                failure = exc
                if self._usage.input_refusal(exc):
                    if not spend.input_limit_failover:
                        self._stop_on_input_refusal(exc)
                    raise
                rejection = spend.rejection(binding, exc)
                if rejection is None and isinstance(exc, Exception):
                    self._stop_guarded_request(exc)
                raise
            finally:
                await self._finish_guarded(checkpoint, binding, response, kwargs, failure=failure,
                                           elapsed=monotonic_ns() - started, rejection=rejection, timing=timing,
                                           coverage_wire=wire)
        return response

    @staticmethod
    def _stop_guarded_request(exc):
        from llmcore.exceptions import PromptBlockedError, RequestScheduleError
        from llmcore.routing.reservations import DestinationChanged, SpendError, SpendUnconfirmed

        if isinstance(exc, DestinationChanged):
            raise DarwinStop("guarded_parent_changed", str(exc)) from None
        if isinstance(exc, PromptBlockedError):
            raise DarwinStop("provider_policy_blocked", "Routing policy blocked the guarded Darwin phase.") from None
        if isinstance(exc, RequestScheduleError) and not exc.during_release:
            raise DarwinStop("provider_schedule_denied", "The guarded Darwin phase could not acquire route capacity.") from None
        if isinstance(exc, SpendError) and not isinstance(exc, SpendUnconfirmed):
            from wairu.sessions.spending import BudgetGuard

            raise DarwinStop(BudgetGuard.failure_status(exc), str(exc)) from None
        # Unwind before the provider manager can retry an ambiguous paid call.
        raise DarwinStop("guarded_reply_unconfirmed", "The guarded Darwin request did not confirm its outcome.") from None

    def _guarded_finish_reason(self, response, native_budget):
        if self._phase in {"think", "think.activity", "finalize"}:
            self._usage.answer_truncated = reply_choice(response).get("finish_reason") == "length"
            if native_budget is not None and self._usage.answer_truncated:
                raise DarwinStop("native_stream_unconfirmed", "The saved native decision reached its output limit.")

    async def _finish_guarded(self, checkpoint, binding, response, kwargs, *, recovering=False, failure=None, elapsed=0,
                              rejection=None, native_input=None, timing=None, coverage_wire=None):
        from wairu.sessions.darwin_parent_spending import PARENT_REJECTION

        spend = self._usage.parent_spend
        provider, instance, model = spend.route(binding)
        extra = None
        guard = None
        if rejection is not None:
            extra = {PARENT_REJECTION: rejection}
            guard = partial(spend.check_rejection, binding)
        elif response is not None:
            if self._checkpoint_result is not None:
                extra = self._checkpoint_result(response)
                if isawaitable(extra):
                    extra = await extra
            elif self._phase == "think":
                extra = self._usage.checkpoint_think_reply(
                    self._provider, model, response, binding["number"], native=bool(kwargs.get("tools")),
                )
            guard = spend.settlement_check(binding, response)
            if failure is None and coverage_wire is not None:
                if evidence := self._usage.decision_evidence_checkpoint(binding["number"], self._phase, coverage_wire):
                    extra = {**(extra or {}), **evidence}
        record = self._usage.observe(provider, model, response, instance=instance,
                                     phase=self._phase.replace(".", "_"), elapsed_ns=elapsed, failure=failure,
                                     has_tool_schemas=bool(kwargs.get("tools")))
        if timing is not None:
            record[NATIVE_STREAM_TIMING] = timing.receipt(confirmed=response is not None and failure is None)
        if "input_refusal" in record:
            guard = partial(spend.check_input_refusal, binding)
        estimate = native_input if recovering else self._native_input
        if estimate is not None:
            record["native_input"] = estimate
        if response is None and recovering:
            record["outcome"] = "failed"
        await checkpoint.finish(binding["number"], record, extra=extra, before_insert=guard, recovering=recovering)
        self._usage.checkpointed = len(self._usage.records)
        await self._usage.save_attempts()


async def repair_darwin_answer(adapter, instance, model, usage, request, checkpoint):
    from llmcore.providers.retry_scope import caller_owns_retries

    from wairu.sessions.darwin_response import repair_wire

    trace = usage.trace
    with trace.attempt(0, 0, 0, darwin_phase="response_repair") if trace else nullcontext():
        observed = None
        if trace is not None:
            from llmcore.routing.observations import ObservationRequest

            fields = trace.darwin_provider_options(tool_catalog=())
            if (observer := fields.get("attempt_observer")) is not None:
                observed = ObservationRequest(observer, usage.parent_pool_name, fields.get("attempt_context"))
        transport = _MeteredDarwinProvider(adapter, usage, instance, observed, "response_repair", checkpoint_result=checkpoint)
        attempts = usage.fly_attempts
        with caller_owns_retries() if attempts is not None and attempts.recorded_turn else nullcontext():
            return await transport.chat_completion(model=model, **repair_wire(request))


class _MeteredDarwinProviderManager:
    def __init__(self, provider_manager: Any):
        self._manager = provider_manager

    def get_provider(self, name: str | None = None) -> Any:
        return self._manager.get_provider(name)

    async def chat_completion_with_retry(self, provider: Any, **kwargs: Any) -> Any:
        usage = _usage_observer.get()
        if usage is None:
            return await self._manager.chat_completion_with_retry(provider, **kwargs)
        remaining = usage.admit()
        if usage.parent_spend is None or not usage.parent_spend.pending_replay:
            usage.require_model_capacity()
        trace = usage.trace
        phase = kwargs.get("operation", "").removeprefix("cognitive.")
        if usage.question_feedback is not None:
            kwargs["context"] = usage.question_feedback.phase_context(kwargs["context"], _workspace_state.get(), phase)
        if usage.inline_images and phase in {"plan", "think", "think.activity", "finalize"}:
            messages = list(kwargs["context"])
            for index in range(len(messages) - 1, -1, -1):
                message = messages[index]
                if message.role == "user":
                    if "content_parts" in message.metadata or message.metadata.get("inline_images"):
                        raise DarwinStop("image_unavailable")
                    messages[index] = message.model_copy(update={"metadata": {
                        **message.metadata, "inline_images": [dict(image) for image in usage.inline_images],
                    }})
                    break
            else:
                raise DarwinStop("image_unavailable")
            kwargs["context"] = messages
        with trace.attempt(len(kwargs.get("tools") or ()), 0, 0, darwin_phase=phase) if trace else nullcontext():
            options = trace.darwin_provider_options(tool_catalog=kwargs.get("tools") or ()) if trace else {}
            observer = options.get("attempt_observer")
            if usage.observer_factory is not None:
                observer = usage.observer_factory(observer)
            request = None
            configured_name = getattr(self._manager, "configured_name", None)
            instance = configured_name(provider) if callable(configured_name) else None
            if instance is None and callable(list_providers := getattr(self._manager, "get_available_providers", None)):
                instance = next((name for name in list_providers() if self._manager.get_provider(name) is provider), None)
            if observer is not None:
                from llmcore.routing.observations import ObservationRequest

                request = ObservationRequest(observer, usage.parent_pool_name, options.get("attempt_context"))
            wrapped = _MeteredDarwinProvider(provider, usage, instance, request, phase)
            # Cover retry delays as well as the adapter await. A provider's
            # own TimeoutError retains its meaning unless our deadline fired.
            deadline = asyncio.timeout(remaining)
            try:
                async with deadline:
                    return await self._manager.chat_completion_with_retry(wrapped, **kwargs)
            except TimeoutError:
                if deadline.expired():
                    raise DarwinStop("deadline") from None
                raise


def darwin_model_calls_metered(manager: Any) -> bool:
    cycle = cognitive_cycle_of(manager)
    return isinstance(getattr(cycle, "provider_manager", None), _MeteredDarwinProviderManager)


def keep_wairu_tool_catalog(manager: Any) -> bool:
    """Use Wairu's tool catalog and report whether model calls are wrapped."""
    if not wrap_wairu_tool_calls(getattr(manager, "_tool_manager", None)):
        return False
    cycle = cognitive_cycle_of(manager)
    provider_manager = getattr(cycle, "provider_manager", None)
    if callable(getattr(type(provider_manager), "chat_completion_with_retry", None)):
        cycle.provider_manager = _MeteredDarwinProviderManager(provider_manager)
        return True
    return False


def wrap_wairu_tool_calls(registry: Any) -> bool:
    """Keep host tool outcomes and tracing on a fresh Darwin tool manager."""
    from llmcore.agents.tools import ToolManager

    if not isinstance(registry, ToolManager):
        return False
    if registry.get_tool_definitions() or registry.get_tool_names():
        raise RuntimeError("Wairu needs a fresh Darwin tool registry before registering its tools")

    def retain_host_tools() -> None:
        # SingleAgentMode.run() calls this on an empty catalog. Empty is valid
        # when Wairu has no tools to expose. This override is per manager.
        return None

    execute_tool = registry.execute_tool

    async def execute_host_tool(tool_call: Any, session_id: str | None = None) -> Any:
        usage = _usage_observer.get()
        call = _HostToolCall(tool_call.name, usage.trace if usage is not None else None)
        if call.trace is not None:
            call.ref = call.trace.propose(call.name)
        registered = registry.get_implementation_key(call.name) is not None
        token = _host_tool_outcome.set(call)
        try:
            result = await execute_tool(tool_call=tool_call, session_id=session_id)
            # Absent a host outcome, the call failed before a guarded handler
            # completed (for example, a tool name missing from the catalog).
            if call.read_post_hook is None and not call.succeeded and not result.is_error:
                return result.model_copy(update={"is_error": True})
            if usage is not None:
                state = _workspace_state.get()
                plain = (usage.source_history.bind_plain(state, tool_call, result, call.plain_source)
                         if call.plain_source is not None and usage.source_history is not None else None)
                if call.read_post_hook is not None:
                    await call.read_post_hook(state, tool_call, result, plain)
                elif (call.source_read or plain is not None) and usage.read_observation is not None:
                    saved = await usage.read_observation.save(state, tool_call, result, **({"plain": plain} if plain else {}))
                    if not saved and _swarm_archive_proposal(tool_call.name, tool_call.arguments):
                        from wairu.sessions.process_jobs import PROPOSE_COUNCIL_READS

                        guidance = ("Try a smaller group of reads and seats." if tool_call.name == PROPOSE_COUNCIL_READS
                                    else "Propose the receipt in a separate call without returning archived quotes.")
                        return result.model_copy(update={
                            "content": f"Wairu could not retain the Council proposal under this turn's read policy. {guidance}",
                            "is_error": True, "error_type": "tool_reported",
                        })
            if not call.succeeded and not result.is_error:
                return result.model_copy(update={"is_error": True})
            return result
        finally:
            _host_tool_outcome.reset(token)
            if not call.settled and not call.effect_started:
                call.event("call.blocked" if registered else "call.unknown")

    registry.load_default_tools = retain_host_tools
    registry.execute_tool = execute_host_tool
    if callable(getattr(type(registry), "restrict_tool_catalog", None)):
        registry.registered_activities_only = True
    return True


def darwin_tool_catalog_scope(manager: Any, tool_allow: Iterable[str] | None):
    """Apply the admitted persona to the engine's currently visible tools."""
    registry = getattr(manager, "_tool_manager", None)
    restrict = getattr(registry, "restrict_tool_catalog", None)
    return restrict(tool_allow) if tool_allow is not None and callable(restrict) else nullcontext()


# ---------------------------------------------------------------------------
# Update normalization
# ---------------------------------------------------------------------------


def _first_attr(update: Any, *names: str) -> Any:
    """First non-``None`` attribute of ``update`` among ``names``."""
    for name in names:
        value = getattr(update, name, None)
        if value is not None:
            return value
    return None


def normalize_streaming_update(update: Any) -> dict[str, Any]:
    """Convert one llmcore streaming update object into a plain dict.

    Handles both attribute spellings — ``IterationUpdate`` (``phase``,
    ``action``, ``action_args``, ``observation``) and
    ``StreamingIterationResult`` (``current_phase``, ``action_name``,
    ``action_summary``, ``observation_summary``).

    Returns:
        Dict with keys ``darwin_iteration``, ``max_iterations``,
        ``progress``, ``status``, ``is_final``, ``message``, ``phase``,
        ``action``, ``action_args``, ``observation``, ``plan_step``,
        ``step_completed``, ``error``, ``tokens_used``, ``duration_ms``,
        ``stop_reason``, ``termination_reason``.
    """
    action = _first_attr(update, "action", "action_name")
    action_args = _first_attr(update, "action_args", "action_summary")
    observation = _first_attr(update, "observation", "observation_summary")
    phase = _first_attr(update, "phase", "current_phase")
    error = getattr(update, "error", None)
    stop_reason = getattr(update, "stop_reason", None)
    # W5: llmcore ≥0.52 stamps WHY the run stopped on the final update
    # (finish_tool / forced_finalize / …); stop_reason mirrors it on final
    # updates, so fall back to it for older shapes.
    termination_reason = getattr(update, "termination_reason", None)
    plan_step = getattr(update, "plan_step", None)

    def _int(value: Any) -> int:
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    def _float(value: Any) -> float:
        try:
            return float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0

    return {
        "darwin_iteration": _int(getattr(update, "iteration", 0)),
        "max_iterations": _int(getattr(update, "max_iterations", 0)),
        "progress": _float(getattr(update, "progress", 0.0)),
        "status": str(getattr(update, "status", "") or ""),
        "is_final": bool(getattr(update, "is_final", False)),
        "message": str(getattr(update, "message", "") or ""),
        "phase": str(phase or "darwin"),
        "action": str(action) if action else None,
        "action_args": str(action_args) if action_args else None,
        "observation": str(observation) if observation else None,
        "plan_step": str(plan_step) if plan_step else None,
        "step_completed": bool(getattr(update, "step_completed", False)),
        "error": str(error) if error else None,
        "tokens_used": _int(getattr(update, "tokens_used", 0)),
        "duration_ms": _float(getattr(update, "duration_ms", 0.0)),
        "stop_reason": str(stop_reason) if stop_reason else None,
        "termination_reason": str(termination_reason) if termination_reason else None,
    }


#: W5 — termination_reason → wairu terminal mode (the "grace" mode is
#: retired: llmcore's in-cycle forced finalize + synthesis fallback
#: guarantee an answer on every forced path, so wairu no longer synthesizes
#: one itself).
_TERMINAL_MODE_BY_REASON: dict[str, str] = {
    # Native / healthy convergence.
    "finish_tool": "converged",
    "final_answer_text": "converged",
    "plan_complete": "converged",
    # The cycle forced an answer at the budget edge — an answer EXISTS.
    "forced_finalize": "forced",
    "synthesis_fallback": "forced",
    "progress_stall_finalized": "forced",
    "max_iterations": "forced",
    # Hard error aborted the run.
    "error": "error",
}


def terminal_mode_from_termination_reason(reason: Any) -> str:
    """Map an llmcore ``termination_reason`` to wairu's terminal mode (W5).

    ``converged`` (finish_tool / final_answer_text / plan_complete),
    ``forced`` (forced_finalize / synthesis_fallback / max_iterations —
    the cycle guarantees an answer on these paths), ``error``, and the
    defensive ``fallback`` for unknown/missing reasons (including
    ``human_approval_required`` / ``update_stopped`` / ``circuit_breaker``
    pauses, where the caller decides what to do next).  The historical
    ``grace`` mode is retired.

    Args:
        reason: The ``termination_reason`` string (or enum; ``None`` ok).

    Returns:
        One of ``"converged"`` | ``"forced"`` | ``"error"`` | ``"fallback"``.
    """
    text = str(getattr(reason, "value", reason) or "").strip().lower()
    return _TERMINAL_MODE_BY_REASON.get(text, "fallback")


# ---------------------------------------------------------------------------
# Usage accounting (llmcore 2.7 — PhaseUsage → session interaction records)
# ---------------------------------------------------------------------------

#: CycleIteration phase outputs that carry a ``PhaseUsage`` (the LLM phases).
_USAGE_PHASE_OUTPUTS: tuple[str, ...] = (
    "plan_output",
    "think_output",
    "validate_output",
    "reflect_output",
)


class DarwinUsage:
    """Settled provider attempts from one turn or streaming segment."""

    def __init__(
        self, tally: UsageTally | None = None, *, trace: TraceRecorder | None = None,
        observer_factory: Callable[..., Any] | None = None,
        admission: Callable[[], float | None] | None = None,
        effects: DarwinEffectCheckpoint | None = None,
        read_observation: DarwinReadObservation | None = None,
        source_history: DarwinSourceHistory | None = None,
        swarm_reports: DarwinSwarmReports | None = None,
        findings: DarwinFindings | None = None,
        attempt_writer: JournalWriter | None = None,
        max_model_attempts: int | None = None,
        fly_attempts: FlyDarwinAttempts | None = None,
        inline_images: Sequence[dict[str, Any]] = (),
        required_check: DarwinCompletionCheck | None = None,
        on_tool_outcome: Callable[[dict[str, Any]], None] | None = None,
        approvals: DarwinApprovalRecorder | None = None,
        correct_read_prefixes: bool = False,
        correct_edit_prefixes: bool = False,
        native_decision_stream_bytes: int | None = None,
        steering: DarwinSteering | None = None,
        parent_spend: Any = None,
        interactive_recording: DarwinRecording | None = None, capture_native_input: bool = False,
        max_phase_input_tokens: int = 0,
        question_feedback: DarwinQuestions | None = None,
        history_retry=None,
    ) -> None:
        self.records: list[dict[str, Any]] = []
        self._tally = tally
        self.trace = trace
        self.observer_factory = observer_factory
        self.failure: dict[str, Any] | None = None
        self.answer_truncated = False
        self._admission = admission
        self.effects = effects
        self.read_observation = read_observation
        self.source_history = source_history
        self.swarm_reports = swarm_reports
        self.findings = findings
        self.attempt_writer = attempt_writer
        self.fly_attempts = fly_attempts
        self.inline_images = tuple(dict(image) for image in inline_images)
        self.required_check = required_check
        self.on_tool_outcome = on_tool_outcome
        self.approvals = approvals
        self.correct_read_prefixes = correct_read_prefixes
        self.correct_edit_prefixes = correct_edit_prefixes
        self.native_decision_stream_bytes = native_decision_stream_bytes
        self.steering = steering
        self.parent_spend = parent_spend
        self.interactive_recording = interactive_recording
        self.capture_native_input = capture_native_input
        self.max_phase_input_tokens = max_phase_input_tokens
        self.question_feedback = question_feedback
        self.history_retry = history_retry
        self.synthesis_checkpoint = None
        self.synthesis_answer = None
        self.stage_deferred_reply = None
        self.checkpointed = 0
        self._max_model_attempts = max_model_attempts
        self._started_model_attempts = 0

    def checkpoint_think_reply(self, provider, model, response, attempt, *, native):
        state = _workspace_state.get()
        if self.stage_deferred_reply is not None:
            if extra := self.stage_deferred_reply(state, provider, model, response, attempt):
                return extra
        if native and self.approvals is not None:
            return self.approvals.stage_response(state, response, attempt)
        return None

    def decision_evidence_checkpoint(self, number, phase, wire, *, history_retry=False):
        context = wire.get("context") or ()
        evidence = self.findings.delivery_checkpoint(
            number, phase, context, history_retry=history_retry,
        ) if self.findings is not None else {}
        return {**evidence, **self.report_coverage_checkpoint(number, phase, context)}

    def report_coverage_checkpoint(self, number, phase, context):
        from wairu.sessions.darwin_swarm_reports import SWARM_COVERAGE_PHASES, SWARM_REPORT_COVERAGE

        reports = self.swarm_reports
        if reports is None or not reports.coverage_limit or phase not in SWARM_COVERAGE_PHASES:
            return {}
        view = reports.decision_coverage(context)
        if view is None and reports.recording.swarm_report_coverage() is None:
            return {}
        return {SWARM_REPORT_COVERAGE: {"attempt": number, "view": view}}

    def live_phase(self, number):
        from wairu.sessions.live_response import live_response_supported, publish_darwin_progress

        recording = self.interactive_recording
        if recording is not None and live_response_supported():
            if at := recording.attempt_sequences.get(number):
                writer = recording.writer
                return publish_darwin_progress(writer.journal.path, writer.id, at)
        return nullcontext()

    @property
    def parent_pool_name(self) -> str | None:
        if self.parent_spend is not None and self.parent_spend.pool is not None:
            return self.parent_spend.pool.name
        return None

    def admit(self) -> float | None:
        if self.effects is not None:
            self.effects.ensure_resolved()
        return self._admission() if self._admission is not None else None

    def require_model_capacity(self) -> None:
        if not self.has_model_capacity():
            raise DarwinStop("model_attempt_limit")

    def has_model_capacity(self, count: int = 1) -> bool:
        return self._max_model_attempts is None or self._started_model_attempts + count <= self._max_model_attempts

    def admit_model_attempt(self) -> None:
        self.admit()
        self.require_model_capacity()
        self.note_model_attempt()

    def note_model_attempt(self) -> None:
        self._started_model_attempts += 1

    @contextmanager
    def track(self, agent_state: Any | None = None):
        token = _usage_observer.set(self)
        workspace_token = _workspace_state.set(agent_state)
        try:
            yield
        finally:
            _workspace_state.reset(workspace_token)
            _usage_observer.reset(token)

    def input_refusal(self, failure):
        if self.max_phase_input_tokens and isinstance(failure, Exception):
            from llmcore.context.recovery import ContextRequestRejected, LocalInputLimitRejection

            if isinstance(failure, ContextRequestRejected) and isinstance(failure.receipt, LocalInputLimitRejection):
                return failure.receipt.record()
        return None

    def observe(self, provider: str, model: str, response: Any, *, instance: str | None = None,
                phase: str = "", elapsed_ns: int = 0, failure: BaseException | None = None,
                usage_currency: str | None = None, has_tool_schemas: bool = False) -> dict[str, Any]:
        # An exhausted retry or a cancelled request can lack usage evidence.
        from wairu.sessions.provider_failure import provider_failure_metadata

        refusal = self.input_refusal(failure)
        diagnosis = (failure.__cause__ if isinstance(failure, DarwinStop) and failure.reason == "native_stream_unconfirmed"
                     else failure)
        self.failure = (provider_failure_metadata(diagnosis, observed_failure=True)
                        if isinstance(diagnosis, Exception) and refusal is None else None)
        outcome = ("interrupted" if isinstance(failure, DarwinStop) else
                   "failed" if self.failure or refusal else "interrupted" if failure is not None else "completed")
        record = {
            "provider": provider, "model": model, "timestamp": datetime.now(timezone.utc).isoformat(),
            "configured_instance": instance, "phase": phase, "elapsed_ns": elapsed_ns,
            "outcome": outcome, "failure": self.failure,
            **({"input_refusal": refusal} if refusal is not None else {}),
        }
        if (phase == "think" and has_tool_schemas and outcome == "completed"
                and getattr(_workspace_state.get(), "single_native_proposal", False) is True
                and isinstance(response, dict) and reply_choice(response).get("finish_reason") == "tool_calls"):
            from llmcore.context.tool_feedback import response_tool_calls

            if calls := response_tool_calls(response):
                record["native_proposal_count"] = len(calls)
        try:
            from llmcore.sessions import usage_observation
        except ImportError:
            usage_observation = None
        if usage_observation is not None:
            observe = getattr(usage_observation, "observed_attempt_usage", usage_observation.observed_provider_usage)
            if observed := observe(response, provider, default_currency=usage_currency):
                record.update({key: value for key, value in observed.items() if key not in ("version", "upstream_provider")})
                if "prompt_tokens" in observed and "completion_tokens" in observed:
                    self._estimate_usage(record, provider, model, response)
        self.add(record)
        return record

    @staticmethod
    def _estimate_usage(record, provider, model, response):
        try:
            from llmcore.agents.cognitive.phases.usage import estimate_phase_usage_cost
        except ImportError:
            from llmcore.agents.cognitive.phases.usage import extract_usage

            usage = extract_usage(response, provider, model)
            if usage and all(getattr(usage, key) == record.get(key, 0) for key in (
                "prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens",
            )) and (not usage.cache_write_tokens or usage.cache_write_in_prompt == record.get("cache_write_in_prompt")):
                record["cost"] = usage.cost
            return
        record["cost"] = estimate_phase_usage_cost(
            provider, model, prompt_tokens=record["prompt_tokens"], completion_tokens=record["completion_tokens"],
            cached_tokens=record.get("cached_tokens", 0), cache_write_tokens=record.get("cache_write_tokens", 0),
            cache_write_in_prompt=record.get("cache_write_in_prompt"),
            cache_write_12h_tokens=record.get("cache_write_12h_tokens"),
        )

    async def save_attempts(self) -> None:
        writer = self.attempt_writer
        if writer is None:
            return
        from wairu.sessions.darwin_attempts import save_darwin_attempt

        try:
            for number, record in enumerate(self.records[writer.tail:], writer.tail + 1):
                await save_darwin_attempt(writer, number, record)
        except Exception as exc:
            logger.debug("Could not save Darwin attempts (%s)", type(exc).__name__)

    def add(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        if self._tally is None or "input_refusal" in record:
            return
        route = UsageRoute.observed(record["provider"], record["model"], record.get("configured_instance"))
        self._tally.record_reported_fee(record.get("reported_cost_usd"), route=route)
        if "prompt_tokens" not in record or "completion_tokens" not in record:
            self._tally.record_unmetered(route=route)
            return
        self._tally.record_call(
            record["prompt_tokens"], record["completion_tokens"],
            route=route, cost_usd=nonnegative_usd(record.get("cost")),
        )
        self._tally.record_token_details(record, route=route)

    def summary(self, start: int = 0) -> dict[str, int | float | None]:
        records = self.records[start:]
        costs = [cost for row in records if (cost := nonnegative_usd(row.get("cost"))) is not None]
        fees = [fee for row in records if (fee := nonnegative_usd(row.get("reported_cost_usd"))) is not None]
        budget_costs = [cost for row in records if (cost := attempt_budget_cost(row)) is not None]
        checkpointed = self.records[start:self.checkpointed]
        return {
            "model_attempts": len(records),
            "unmetered_attempts": sum(
                not (row.get("input_refusal") or attempt_has_token_counts(row))
                for row in records
            ),
            **({"input_refusals": refused} if (refused := sum("input_refusal" in row for row in records)) else {}),
            "input_tokens": sum(row.get("prompt_tokens", 0) for row in records),
            "output_tokens": sum(row.get("completion_tokens", 0) for row in records),
            "total_tokens": sum(map(attempt_total_tokens, records)),
            "priced_attempts": len(costs),
            "estimated_cost_usd": fsum(costs) if costs else None,
            "budget_cost_usd": fsum(budget_costs) if budget_costs else None,
            **({"reported_fees_usd": fsum(fees), "fee_calls": len(fees)} if fees else {}),
            **({"checkpointed_tokens": sum(map(attempt_total_tokens, checkpointed)),
                "checkpointed_cost_usd": fsum(attempt_budget_cost(row) or 0.0 for row in checkpointed)}
               if checkpointed else {}),
        }


def usage_records_from_iterations(iterations: Any) -> list[dict[str, Any]]:
    """Build ``record_agent_usage`` records from cycle iterations.

    llmcore's enhanced cognitive cycle stamps per-phase token/cost usage
    (``PhaseUsage``, plan 2.7) onto the PLAN/THINK/VALIDATE/REFLECT outputs
    of each ``CycleIteration``. Wairu flushes these phase records through
    ``LLMCore.record_agent_usage`` at run/segment end
    — which makes ``get_session_token_stats`` (and headless ``tokens_used``)
    non-zero for Darwin turns.

    Args:
        iterations: ``EnhancedAgentState.iterations`` (or a slice of it).

    Returns:
        One record per phase usage with any non-zero token count:
        ``{provider, model, prompt_tokens, completion_tokens, total_tokens,
        cost}``, with cache counts and iteration timestamp when available.
    """
    records: list[dict[str, Any]] = []
    for iteration in iterations or []:
        timestamp = getattr(iteration, "completed_at", None) or getattr(iteration, "started_at", None)
        for attr in _USAGE_PHASE_OUTPUTS:
            usage = getattr(getattr(iteration, attr, None), "usage", None)
            if usage is None:
                continue

            def _tokens(value: Any) -> int:
                try:
                    return max(0, int(value or 0))
                except (TypeError, ValueError):
                    return 0

            prompt = _tokens(getattr(usage, "prompt_tokens", 0))
            completion = _tokens(getattr(usage, "completion_tokens", 0))
            total = _tokens(getattr(usage, "total_tokens", 0))
            if not (prompt or completion or total):
                continue
            record = {
                "provider": getattr(usage, "provider", None) or "unknown",
                "model": getattr(usage, "model", None) or "unknown",
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
                "cost": getattr(usage, "cost", None),
            }
            for key in ("cached_tokens", "cache_write_tokens"):
                if count := _tokens(getattr(usage, key, None)):
                    record[key] = count
            write_scope = getattr(usage, "cache_write_in_prompt", False)
            if write_scope is not False and record.get("cache_write_tokens"):
                record["cache_write_in_prompt"] = write_scope
            if (retention := getattr(usage, "cache_write_12h_tokens", None)) is not None:
                record["cache_write_12h_tokens"] = retention
            if isinstance(timestamp, datetime):
                record["timestamp"] = timestamp.isoformat()
            records.append(record)
    return records


async def record_darwin_usage(
    llmcore: Any, session_id: str, iterations: Any, *, observed: DarwinUsage | None = None, after_iteration: int = 0,
) -> int:
    """Persist provider attempts or fall back to usage on completed phases.

    Never raises — usage telemetry must not break a turn.  Older llmcore
    builds without ``record_agent_usage`` are silently skipped.

    Args:
        llmcore: The ``LLMCore`` instance (or anything exposing an async
            ``record_agent_usage(session_id, records)``).
        session_id: llmcore session id the run wrote its episodes under.
        iterations: ``EnhancedAgentState.iterations`` (or a new-since-cursor
            slice for segmented streams).
        observed: Attempt collector scoped to this turn or streaming segment.
        after_iteration: Earlier phase records already belong to other runs.

    Returns:
        Number of records flushed (0 on no usage, missing API, or failure).
    """
    try:
        if observed is not None and observed.records:
            records = observed.records
        else:
            records = usage_records_from_iterations(
                iteration for iteration in iterations or ()
                if getattr(iteration, "iteration_number", after_iteration + 1) > after_iteration
            )
            if observed is not None:
                for record in records:
                    observed.add(record)
        if observed is not None:
            await observed.save_attempts()
        recorder = getattr(llmcore, "record_agent_usage", None)
        if recorder is None or not records:
            return 0
        await recorder(session_id, records)
        return len(records)
    except Exception as e:  # best-effort: log-on-failure only
        logger.warning("record_agent_usage failed (non-fatal): %s", e)
        return 0


# ---------------------------------------------------------------------------
# State preparation + streaming drive
# ---------------------------------------------------------------------------


def prepare_streaming_state(
    single_agent: Any,
    agent_state: Any,
    *,
    goal: str,
    session_id: str,
    context: str = "",
    persona: Optional[str] = None,
) -> None:
    """Best-effort replication of ``EnhancedSingleAgent.run()`` state setup.

    Stamps goal/session/context onto the caller-owned state, clears a stale
    ``awaiting_human_approval`` flag (a new stream segment means the human
    already decided to continue), preloads default tools when the manager's
    ToolManager is empty, and applies a persona.  Every step is best-effort —
    a partial setup must never block the stream.

    Args:
        persona: An llmcore persona id (F7) to apply, or ``None`` for the
            default persona.  ``CognitiveCycle.run_streaming`` takes no
            ``persona=`` argument, so wairu applies the requested persona to
            the caller-owned agent_state here (the same effect ``run()`` gets
            from its ``persona=`` param).
    """
    try:
        if goal:
            agent_state.goal = goal
        if session_id:
            agent_state.session_id = session_id
        if context:
            agent_state.context = context
        if getattr(agent_state, "awaiting_human_approval", False):
            agent_state.awaiting_human_approval = False
            agent_state.pending_approval_prompt = None
    except Exception as e:
        logger.debug("Darwin streaming state prepare skipped: %s", e)

    # Parity with run(persona=...): resolve + apply the requested persona
    # (None = default). F7 passes an llmcore builtin id here.
    try:
        resolve = getattr(single_agent, "_resolve_persona", None)
        apply_config = getattr(single_agent, "_apply_persona_config", None)
        resolved = resolve(persona) if callable(resolve) else None
        if resolved is not None and callable(apply_config):
            apply_config(agent_state, resolved)
    except Exception as e:
        logger.debug("Darwin streaming persona setup skipped: %s", e)


async def stream_cognitive_updates(
    manager: Any,
    *,
    agent_state: Any,
    session_id: str,
    goal: str,
    max_iterations: int = 10,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    context: str = "",
    persona: Optional[str] = None,
    skip_validation: bool = True,
    effort: str | None = None,
    listed_effort: bool = False,
    pin_route: bool = False,
    usage: DarwinUsage | None = None,
    before_publish: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    synthesis_on_progress_stall: bool | None = None,
    tool_allow: Iterable[str] | None = None,
    iteration_tool_scope: Callable[[], Iterable[str] | None | Awaitable[Iterable[str] | None]] | None = None,
    iteration_tool_definition: Callable[[Any], Any] | None = None,
    optional_phase_gate: Callable[[str, Any, Any], str | None] | None = None,
    final_answer_gate: Callable[[Any, Any], str | None] | None = None,
    native_decision_prompt: bool | None = None,
    act_resume: ActResumeCheckpoint | None = None,
    decision_resume: NativeDecisionCheckpoint | None = None,
    observe_resume: ObserveResumeCheckpoint | None = None,
    reflect_initial_context: bool = False,
    history_limits: dict[str, int] | None = None,
    synthesis_resume: str | None = None,
    history_summary_projection: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    prepare_history_projection: Callable[[Any, tuple[int, ...]], Awaitable[None]] | None = None,
    project_source_observation: Callable[[Any, Any, int], Awaitable[str | None]] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Drive ``cognitive_cycle.run_streaming`` and yield normalized dicts.

    Args:
        manager: An llmcore ``EnhancedAgentManager`` (or compatible fake).
        agent_state: Caller-owned ``EnhancedAgentState`` continued across
            stream segments (resume / approve-and-retry).
        session_id: llmcore session id for episodic memory.
        goal: The goal driving this stream segment.
        max_iterations: Darwin iteration budget for this segment.
        provider: Optional provider override.
        model: Optional model override.
        context: Optional prompt augmentation stamped onto the state.
        persona: Optional llmcore persona id (F7) applied to the agent_state
            (``None`` = default persona).
        skip_validation: Bypass llmcore's internal VALIDATE safety phase
            (default True). Wairu governs plugin tools at its bridged
            handler — HITL approval, SF-1 moderation, the F7 persona
            allowlist, and F3 pre/post-tool hooks — so llmcore's separate
            LLM safety-validator is redundant and, worse, non-deterministically
            REJECTS legitimate tool calls (registry + safety judge), which
            starves the cycle of observations so it never converges.  wairu's
            handler remains the real gate.
        effort: Validated reasoning effort for the direct provider and model.
        listed_effort: Use the effort parameter from the provider's live catalog.
        pin_route: Require the selected provider and model even with default effort.
        usage: Optional collector for provider attempts made in this stream.
        before_publish: Optional host work to run at the completed update boundary.
        synthesis_on_progress_stall: Optional per-run override of the engine's
            terminal synthesis policy for progress stalls.
        tool_allow: Admitted persona tool names. An empty iterable admits
            no tools, and `None` leaves the catalog unrestricted.
        iteration_tool_scope: Optional further narrowing for a single engine update.
        iteration_tool_definition: Project descriptions and schemas during narrowed updates.
        optional_phase_gate: Skip an eligible PLAN or REFLECT call for a hosted decision.
        final_answer_gate: Optional host admission for a final THINK decision.
        native_decision_prompt: Preferred prompt for native schema requests on this run.
        act_resume: The saved native proposal to continue in the first iteration.
        decision_resume: The saved buffered decision to pass through validation.
        observe_resume: The settled native result to observe in the saved iteration.
        reflect_initial_context: Include admitted run context in reflection requests.
        history_limits: Limits on prior iterations and excerpt text for this run.
        synthesis_resume: The original reason of a recorded terminal synthesis phase.
        history_summary_projection: Apply a recorded run's prompt-only history projection.
        prepare_history_projection: Take bounded workspace snapshots for one history rendering.
        project_source_observation: Supply current source guidance before observing a saved read.

    Yields:
        One :func:`normalize_streaming_update` dict per Darwin iteration.

    Raises:
        RuntimeError: When the streaming surface is unavailable.
    """
    cycle = cognitive_cycle_of(manager)
    if cycle is None or not callable(getattr(cycle, "run_streaming", None)):
        raise RuntimeError("Darwin streaming surface unavailable on this llmcore")
    if history_limits:
        from wairu.sessions.darwin_history import limit_darwin_history

        cycle = limit_darwin_history(cycle, history_limits)
    if usage is not None and usage.history_retry is not None:
        cycle = copy(cycle)
        cycle.prompt_registry = usage.history_retry.registry(cycle.prompt_registry)
    if history_summary_projection is not None:
        cycle = cycle.with_history_summary_projection(
            history_summary_projection,
            **({"prepare": prepare_history_projection, "project_observation": project_source_observation}
               if prepare_history_projection is not None or project_source_observation is not None else {}),
        )
    if final_answer_gate is not None:
        apply_gate = getattr(cycle, "with_final_answer_gate", None)
        if not callable(apply_gate):
            raise ValueError("The installed llmcore cannot defer a focused Darwin decision.")
        cycle = apply_gate(final_answer_gate)
    if optional_phase_gate is not None:
        apply_gate = getattr(cycle, "with_optional_phase_gate", None)
        if not callable(apply_gate):
            raise ValueError("The installed llmcore cannot gate optional Darwin phases.")
        cycle = apply_gate(optional_phase_gate)
    cycle_config = getattr(cycle, "agents_config", None)
    inventory = getattr(cycle_config, "tool_inventory", None)
    native_override = native_decision_prompt is not None and type(getattr(inventory, "native_decision_prompt", None)) is bool
    direct_route = pin_route or effort is not None
    if native_override or direct_route:
        # Keep per-turn provider and prompt choices on a copy of the shared cycle.
        cycle = copy(cycle)
    if native_override:
        cycle.agents_config = cycle_config.model_copy(update={
            "tool_inventory": inventory.model_copy(update={"native_decision_prompt": native_decision_prompt}),
        })
    if direct_route:
        provider_manager = getattr(cycle, "provider_manager", None)
        if not provider or not model or not callable(getattr(provider_manager, "chat_completion_with_retry", None)):
            raise ValueError("Darwin requires a direct provider and model for this launch.")
        cycle.provider_manager = _DarwinDirectRoute(provider_manager, provider, model, effort, listed_effort)

    single_agent = getattr(manager, "single_agent", None)
    prepare_streaming_state(
        single_agent,
        agent_state,
        goal=goal,
        session_id=session_id,
        context=context,
        persona=persona,
    )

    kwargs: dict[str, Any] = {
        "agent_state": agent_state,
        "session_id": session_id,
        "max_iterations": max_iterations,
        "provider_name": provider,
        "model_name": model,
        "skip_validation": skip_validation,
    }
    agents_config = getattr(single_agent, "_agents_config", None)
    if (synthesis_on_progress_stall is not None
            and getattr(cycle, "supports_progress_stall_finalization", False) is True):
        from llmcore.config.agents_config import AgentsConfig

        base = agents_config or getattr(cycle, "agents_config", None)
        base = base if isinstance(base, AgentsConfig) else AgentsConfig()
        convergence = base.convergence.model_copy(update={"synthesis_on_progress_stall": synthesis_on_progress_stall})
        agents_config = base.model_copy(update={"convergence": convergence})
    if agents_config is not None:
        kwargs["agents_config"] = agents_config
    if usage is not None and usage.history_retry is not None and usage.history_retry.enabled("finalize"):
        if getattr(cycle, "supports_synthesis_resume", False) is not True:
            raise ValueError("The installed llmcore cannot recover Darwin synthesis.")
        from llmcore.agents.cognitive.phases.cycle import synthesis_answer

        usage.synthesis_answer = partial(synthesis_answer, convergence=getattr(agents_config, "convergence", None))
    if synthesis_resume is not None:
        from llmcore.agents.cognitive.models import TerminationReason

        kwargs["synthesis_resume"] = TerminationReason(synthesis_resume)
    if act_resume is not None:
        if getattr(cycle, "supports_act_resume", False) is not True:
            raise ValueError("The installed llmcore cannot reopen the saved native proposal.")
        kwargs["act_resume"] = act_resume
    if decision_resume is not None:
        if getattr(cycle, "supports_native_decision_resume", False) is not True:
            raise ValueError("The installed llmcore cannot reopen the saved Darwin decision.")
        kwargs["decision_resume"] = decision_resume
    if observe_resume is not None:
        if getattr(cycle, "supports_observe_resume", False) is not True:
            raise ValueError("The installed llmcore cannot observe the saved Darwin result.")
        kwargs["observe_resume"] = observe_resume
    if reflect_initial_context:
        if getattr(cycle, "supports_initial_context_in_reflection", False) is not True:
            raise ValueError("The installed llmcore cannot include saved run context in Darwin reflection.")
        kwargs["reflect_initial_context"] = True

    iterations = getattr(agent_state, "iterations", ())
    last_iteration = iterations[-1] if iterations else None
    trace = usage.trace if usage is not None else None
    admitted_tools = None if tool_allow is None else frozenset(tool_allow)
    project_definitions = getattr(getattr(manager, "_tool_manager", None), "project_tool_definitions", None)
    if iteration_tool_definition is not None and not callable(project_definitions):
        raise ValueError("The installed llmcore cannot project scoped Darwin tool definitions.")
    async with aclosing(cycle.run_streaming(**kwargs)) as updates:
        while True:
            mark = trace.mark_darwin_iteration() if trace is not None else None
            with usage.track(agent_state) if usage is not None else nullcontext():
                try:
                    scope = iteration_tool_scope() if iteration_tool_scope is not None else None
                    if isawaitable(scope):
                        scope = await scope
                    projection = (project_definitions(iteration_tool_definition)
                                  if scope is not None and iteration_tool_definition is not None else nullcontext())
                    with darwin_tool_catalog_scope(manager, admitted_tools), darwin_tool_catalog_scope(manager, scope), projection:
                        update = await anext(updates)
                except StopAsyncIteration:
                    return
                normalized = normalize_streaming_update(update)
                if before_publish is not None:
                    await before_publish(normalized)
            if mark is not None:
                trace.darwin_update(mark, normalized)
            iterations = getattr(agent_state, "iterations", ())
            if iterations and (iteration := iterations[-1]) is not last_iteration:
                last_iteration = iteration
                proposed = getattr(getattr(iteration, "think_output", None), "proposed_action", None)
                result = getattr(getattr(iteration, "act_output", None), "tool_result", None)
                if result is not None and proposed is not None and proposed.name == normalized["action"]:
                    normalized["tool_failed"] = result.is_error
            yield normalized


# ---------------------------------------------------------------------------
# W4 — THE darwin tool-handler builder (one enforcement pipeline)
# ---------------------------------------------------------------------------


def _emit_outcome(
    on_outcome: Optional[Callable[[dict[str, Any]], None]],
    name: str,
    approved: bool,
    ok: bool,
    execution: Optional[dict[str, Any]] = None,
    *,
    denied: bool = False,
    unconfirmed: bool = False,
    effect: str | None = None,
    hook=None,
    argument_issue: dict | None = None,
) -> None:
    """Publish one outcome per invocation without tool arguments or output."""
    usage = _usage_observer.get()
    check = usage.required_check if usage is not None else None
    conflicts = check.active_conflicts if check is not None and name == "run_command" else []
    pipeline_runner = check.active_pipeline_runner if check is not None and name == "run_command" else None
    ok = ok and not (conflicts or pipeline_runner)
    active = _host_tool_outcome.get()
    if active is not None and active.name == name:
        detached = execution is not None and shell_detached(name, execution)
        active.succeeded = ok or detached
        active.settled = True
        if not approved:
            active.event("call.denied" if denied else "call.blocked", hook=hook, argument_issue=argument_issue)
        elif detached:
            active.event("effect.detached", hook=hook)
        elif unconfirmed or (execution is not None and (
            shell_result_summary(name, execution).get("state") == "unconfirmed"
            or execution.get("error_code") == "outcome_unknown"
        )):
            active.event("effect.unconfirmed", hook=hook)
        else:
            active.event("effect.succeeded" if ok else "effect.failed", hook=hook)
    observer = usage.on_tool_outcome if usage is not None else None
    if on_outcome is None and check is None and observer is None:
        return

    try:
        outcome = {"name": name, "approved": approved, "ok": ok}
        if effect is not None:
            outcome["effect"] = effect
        if execution is not None:
            outcome.update(tool_error_summary({**execution, "tool_name": name}))
            outcome.update(shell_result_summary(name, execution))
            if corrections := execution.get("read_path_corrections"):
                outcome["read_path_corrections"] = corrections
            if execution.get("edit_path_corrected"):
                outcome["edit_path_corrected"] = True
        if argument_issue is not None:
            outcome.update(error_code="invalid_args", argument_issue=argument_issue)
        if unconfirmed:
            outcome["state"] = "unconfirmed"
        if conflicts:
            outcome["test_summary_conflicts"] = conflicts
        if pipeline_runner:
            outcome["test_pipeline_runner"] = pipeline_runner
        if check is not None:
            check.observe_outcome(outcome, denied=denied)
        if observer is not None:
            observer(outcome)
        if on_outcome is not None:
            on_outcome(outcome)
    except Exception as exc:  # pragma: no cover - telemetry must not kill tools
        logger.debug("Darwin tool outcome callback failed: %s", exc)


def tool_argument_feedback_enabled(config: dict) -> bool:
    enabled = config.get("tool_argument_feedback", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.darwin].tool_argument_feedback must be a boolean.")
    return enabled


async def prepare_darwin_file_approval(name, arguments, preview) -> str | None:
    """Save the exact native review before publication to an interactive client."""
    usage = _usage_observer.get()
    if usage is None or usage.approvals is None:
        return None
    state = _workspace_state.get()
    if preview is None:
        matched = usage.approvals.matches(state, name, arguments, effective=True)
        if matched and usage.approvals.recoverable_file_review:
            from wairu.sessions.darwin_approval import StaleDarwinFileReview

            raise StaleDarwinFileReview("The saved patch preview is stale.")
        if matched or usage.approvals.path_correction:
            raise DarwinStop("approval_changed", "The saved patch preview is stale. Inspect the worktree before continuing.")
        return None
    return await usage.approvals.prepare(state, name, arguments, preview)


def darwin_review_path_correction() -> str | None:
    usage = _usage_observer.get()
    if usage is not None and usage.approvals is not None:
        approval = usage.approvals.pending
        if approval and approval.get("path_correction"):
            return approval["act"]["action"]["arguments"]["path"]
    return None


async def prepare_darwin_shell_approval(tool, arguments):
    usage = _usage_observer.get()
    if (usage is None or usage.approvals is None or tool.name != "run_command"
            or (usage.required_check is not None and usage.required_check.active)):
        return None, None
    return await usage.approvals.prepare_shell(_workspace_state.get(), tool, arguments)


async def deny_darwin_tool_approval(name, arguments) -> None:
    usage = _usage_observer.get()
    if usage is not None and usage.approvals is not None:
        await usage.approvals.deny(_workspace_state.get(), name, arguments)


async def decide_darwin_tool_approval(prompt, *, recorded):
    usage = _usage_observer.get()
    if recorded and usage is not None and usage.approvals is not None:
        return await usage.approvals.decide(prompt)
    return await prompt()


def _argument_retry_message(error: ValueError, issue: dict, schema: dict) -> str:
    violations = issue.get("violations", ())
    details = (
        f"{error}.",
        format_tool_proposal_issue(issue, include_position=False) if violations else None,
        format_tool_argument_contract(schema),
        format_nested_tool_argument_contract(schema, violations),
    )
    return " ".join(part for part in details if part)


def _swarm_archive_proposal(name, arguments):
    from wairu.sessions.process_jobs import PROPOSE_COUNCIL_READS, READ_SWARM_RESULT

    return name == PROPOSE_COUNCIL_READS or name == READ_SWARM_RESULT and (
        arguments.get("council_read_id") is not None or arguments.get("council_seats") is not None
    )


def _rejected_arguments(message: str) -> Any:
    if _host_tool_outcome.get() is not None:
        try:
            from llmcore.models import ToolFailure
        except ImportError:
            pass
        else:
            return ToolFailure(message, kind="invalid_arguments")
    raise ValueError(message) from None


async def _bind_reviewed_edit(
    tool: Any, arguments: dict[str, Any], preview: MutationPreview,
) -> dict[str, Any]:
    from wairu.sessions.coding_receipts import local_edit
    from wairu.sessions.darwin_approval import StaleDarwinFileReview
    from wairu.sessions.mutation_preview import MutationPreview, bind_mutation_revision, mutation_preview_is_current

    if not isinstance(preview, MutationPreview) or not local_edit(tool):
        raise PermissionError(f"Tool '{tool.name}' received an invalid approval result")
    if preview.error or preview.proposed_revision is None:
        raise PermissionError(f"Tool '{tool.name}' received an incomplete file preview")
    if not await asyncio.to_thread(mutation_preview_is_current, tool.name, arguments, tool, preview):
        raise StaleDarwinFileReview("Stale file revision: re-read the file and propose a new edit for review")
    try:
        return bind_mutation_revision(arguments, preview)
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc


def build_darwin_tool_handler(
    tool_def: Any,
    *,
    persona_allow: Optional[Callable[[], Optional[Iterable[str]]]] = None,
    hooks: Optional[Callable[[], Any]] = None,
    moderation: Optional[Callable[[], Any]] = None,
    approval: Optional[ApprovalStrategy] = None,
    private_council=None,
    swarm=None,
    coordination_replay=None,
    policy_shell_review: bool = False,
    policy_file_review: bool = False,
    policy_read_observation: bool = False,
    recorder: Optional[Callable[[str, Any], None]] = None,
    on_outcome: Optional[Callable[[dict[str, Any]], None]] = None,
    tool_argument_feedback: bool = True,
    focus_rejection: Callable[[str], bool] | None = None,
) -> Callable[..., Awaitable[Any]]:
    """Build THE llmcore implementation for one bridged Wairu tool (W4).

    Replaces the three divergent per-surface closures (fly manager, REPL,
    headless) with one pipeline in a FIXED enforcement order:

        authority → argument schema → pre_tool → moderation → approval → authority → execute →
        record-result → post_tool

    Rationale (plan §3.4): the persona allowlist is the cheapest security
    boundary, so it runs first; the operator's deterministic ``pre_tool``
    veto runs before paying for remote moderation; approval is never asked
    for a call moderation would block, and gates the EXACT call as the final
    check before execution; the F9 raw-result recorder runs before the
    purely observational ``post_tool`` hook.

    NOTE (behavior change, release-noted): on the fly path approval used to
    run FIRST — it now runs after ``pre_tool``/moderation, so a hook-vetoed
    or moderation-blocked call no longer queues a pending approval.

    Args:
        tool_def: The wairu :class:`~wairu.plugins.base.ToolDefinition`.
        persona_allow: Zero-arg supplier of the ACTIVE persona's tool
            allowlist, evaluated at admission and again before execution;
            ``None``/returning ``None`` = no restriction.  A forbidden tool
            raises ``PermissionError`` before anything else runs.
        hooks: Zero-arg supplier of the F3
            :class:`~wairu.sessions.hooks.HookRunner` (suppliers because the
            fly manager builds handlers before its hook runner exists);
            ``None``/returning ``None`` disables hooks.  Only a deliberate
            non-zero ``pre_tool`` exit blocks; hook infrastructure failures
            allow the tool.
        moderation: Zero-arg supplier of the SF-1 moderation guard; a BLOCK
            on the rendered call (``name(json-args)``) raises
            ``RuntimeError('blocked by moderation: ...')``.
        approval: The per-surface :data:`ApprovalStrategy`; consulted only
            when ``tool_def.requires_approval`` and expected to RAISE
            ``PermissionError`` to deny. It can return the reviewed file
            preview to bind the writer to its pre-image. A tool that requires
            approval is denied when the host has no approval strategy.
        recorder: Optional F9 raw-result sink ``(tool_name, structured)`` —
            called when the handler returns a payload, before ``post_tool``.
        on_outcome: Optional sink for the redacted outcome of each call.
        focus_rejection: Admit a correction after a known scoped patch refusal.

    Returns:
        The async handler registered into llmcore's ToolManager.
    """

    from wairu.plugins.patch_files import PATCH_FILES
    from wairu.plugins.workspace import WORKSPACE_PATH_PREFIX, read_path_hint_scope, repeated_workspace_path
    from wairu.sessions.batch_patch import bound_patch
    from wairu.sessions.coding_receipts import local_edit
    from wairu.sessions.darwin_approval import StaleDarwinFileReview, recorded_local_shell
    from wairu.sessions.darwin_edit_gate import FocusedPatchRejection
    from wairu.sessions.darwin_effects import approved_file_image
    from wairu.sessions.darwin_read_observation import WORKSPACE_SEARCH_READERS, is_observation_reader
    from wairu.sessions.process_jobs import SWARM_ARCHIVE_READERS
    from wairu.sessions.darwin_source_guidance import correct_workspace_reads, workspace_read_resolver
    from wairu.sessions.tool_outcomes import FOCUSED_PATCH_REJECTED
    from wairu.sessions.tool_dispatch import (
        TOOL_NOT_ALLOWED_ERROR,
        _is_builtin_shell,
        _is_builtin_whole_file_reader,
        _run_tool_invocation,
        argument_schema_issue,
        execute_source_tool,
        execute_tool,
        tool_argument_schema,
        tool_failure,
        validate_tool_arguments,
    )

    name = tool_def.name
    implementation = tool_def.handler
    idempotent = getattr(tool_def, "idempotent", False) is True
    schema = deepcopy(tool_argument_schema(tool_def))
    metadata = darwin_tool_metadata(tool_def)
    native_edit = local_edit(tool_def)
    batch = bound_patch(tool_def) if name == PATCH_FILES and tool_def.execution_target != "remote" else None
    records_headless_edit = (policy_file_review and metadata["requires_approval"] and not idempotent
                             and (native_edit or (batch is not None and batch.workspace_only)))
    source_read = is_observation_reader(tool_def, workspace_searches=True, swarm_results=True)
    plain_reader = name == "read_file" and _is_builtin_whole_file_reader(tool_def)
    records_headless_hooks = (records_headless_edit or swarm is not None or private_council is not None
                              or (policy_shell_review and recorded_local_shell(tool_def)))
    resolve_edit_path = None
    if native_edit and name in ("patch_file", "edit_file"):
        resolve_edit_path = partial(implementation.__self__._resolve, write=True)
    correctable_edit = resolve_edit_path is not None and getattr(implementation.__self__, "worker_checkout", None) is None

    def require_authority() -> None:
        allow = persona_allow() if persona_allow is not None else None
        if allow is not None and name not in allow:
            logger.warning(
                "Blocked disallowed Darwin tool call %r (not in active persona allowlist)",
                name,
            )
            _emit_outcome(on_outcome, name, False, False)
            raise PermissionError(TOOL_NOT_ALLOWED_ERROR.format(name=name))
        if (
            tool_def.name != name
            or tool_def.handler is not implementation
            or (getattr(tool_def, "idempotent", False) is True) != idempotent
            or darwin_tool_metadata(tool_def) != metadata
            or tool_argument_schema(tool_def) != schema
        ):
            _emit_outcome(on_outcome, name, False, False)
            raise PermissionError(f"Tool '{name}' changed after registration. Use the current tool catalog.")

    def stale_review_result():
        from llmcore.models import ToolFailure

        message = ("stale_target: The reviewed file changed before dispatch. No edit was applied. "
                   "Re-read the current file and propose a new edit for approval.")
        _emit_outcome(on_outcome, name, False, False, tool_failure("stale_target", message))
        return ToolFailure(message, kind="stale_target")

    async def handler(**arguments: Any) -> Any:
        usage = _usage_observer.get()
        record_plain = plain_reader and usage is not None and usage.source_history is not None and usage.source_history.plain_enabled
        record_source = (source_read and usage is not None and usage.read_observation is not None
                         and (name not in WORKSPACE_SEARCH_READERS or usage.read_observation.workspace_searches)
                         and (name not in SWARM_ARCHIVE_READERS or usage.read_observation.swarm_result_bytes))
        if usage is not None:
            usage.admit()
        risk = metadata["risk_level"]
        require_authority()
        approvals = usage.approvals if usage is not None else None
        state = _workspace_state.get()
        restored_review = approvals is not None and approvals.matches(state, name, arguments)
        pending_decision = approvals is not None and approvals.matches_decision(state, name, arguments)
        if coordination_replay is not None:
            iteration = getattr(state, "current_iteration", None)
            proposed = getattr(getattr(iteration, "think_output", None), "proposed_action", None)
            if (not (restored_review or pending_decision) or proposed is None
                    or (iteration.iteration_number, proposed.model_dump(mode="json")) != coordination_replay):
                raise PermissionError(f"Tool '{name}' is available only for the saved proposal.")
        try:
            validate_tool_arguments(arguments, schema, label=f"Tool '{name}'",
                                    schema_limits=tool_argument_feedback, schema_fields=tool_argument_feedback)
        except ValueError as error:
            if not tool_argument_feedback:
                _emit_outcome(on_outcome, name, False, False)
                raise
            issue = argument_schema_issue(error, name)
            _emit_outcome(on_outcome, name, False, False, argument_issue=issue)
            return _rejected_arguments(_argument_retry_message(error, issue, schema))
        if _swarm_archive_proposal(name, arguments) and not record_source:
            _emit_outcome(on_outcome, name, False, False)
            return _rejected_arguments("Use recorded Darwin with a positive Swarm result observation allowance for a Council proposal.")
        if restored_review and approvals.pending.get("invalidated"):
            return stale_review_result()
        edit_path = None
        saved_correction = approvals.path_correction if approvals is not None else None
        path = arguments.get("path")
        may_correct = (correctable_edit and pending_decision and usage.correct_edit_prefixes
                       and (name != "patch_file" or arguments.get("old_string")))
        if saved_correction is not None and (not correctable_edit or not isinstance(path, str)):
            raise DarwinStop("approval_changed", "The saved patch path correction is unavailable.")
        if (resolve_edit_path is not None and isinstance(path, str) and (
                saved_correction is not None or (not restored_review and (may_correct or tool_argument_feedback)))):
            suggested = await asyncio.to_thread(repeated_workspace_path, path, resolve_edit_path, kind="file")
            if saved_correction is not None or (suggested is not None and may_correct):
                try:
                    effective = await approvals.correct_edit_path(tool_def, arguments, suggested)
                except StaleDarwinFileReview:
                    if not restored_review:
                        raise
                    await approvals.invalidate_file_review()
                    return stale_review_result()
                if effective is not None:
                    arguments = effective
                    edit_path = suggested
            if suggested is not None and edit_path is None and tool_argument_feedback:
                _emit_outcome(on_outcome, name, False, False, {"success": False, "error_code": WORKSPACE_PATH_PREFIX})
                return _rejected_arguments(
                    f"The path repeats the workspace folder name. Retry {name} with path {json.dumps(suggested)}. "
                    "Keep the intended edit arguments and submit the corrected call for review."
                )
        arguments = deepcopy(arguments)
        read_paths = []
        if usage is not None and usage.correct_read_prefixes and (resolver := workspace_read_resolver(tool_def)):
            arguments, read_paths = await asyncio.to_thread(correct_workspace_reads, name, arguments, resolver)
        recording = getattr(usage, "interactive_recording", None)
        if recording is not None and (readers := recording.opening.get("participant_read_scope")) is not None:
            from wairu.sessions.participant_guidance import (
                participant_patch,
                participant_patch_error,
                participant_read_error,
            )

            workspace = recording.writer.workspace
            advice = recording.opening["participant_guidance"]
            if (batch is not None and batch.workspace_only and not idempotent and recording.repl_grouped_patches
                    and participant_patch(tool_def, None, advice)):
                issue = await asyncio.to_thread(participant_patch_error, arguments, workspace, advice["patch_paths"])
            elif name in readers and idempotent:
                issue = await asyncio.to_thread(participant_read_error, tool_def, None, arguments, workspace)
            else:
                _emit_outcome(on_outcome, name, False, False, denied=True)
                raise PermissionError("The tool is outside the recorded Darwin participant review scope.")
            if issue:
                if restored_review and approvals.recoverable_file_review:
                    await approvals.invalidate_file_review()
                    return stale_review_result()
                _emit_outcome(on_outcome, name, False, False, denied=True)
                return _rejected_arguments(issue)
        check = usage.required_check if usage is not None else None
        if check is not None:
            try:
                check.guard_invocation(tool_def, arguments)
            except PermissionError:
                _emit_outcome(on_outcome, name, False, False, denied=True)
                raise
        active_check = check if check is not None and check.active and name == "run_command" else None
        checkpoint = usage.effects if usage is not None and active_check is None else None
        effects = checkpoint if not idempotent else None
        grouped_patch = batch is not None and effects is not None and effects.grouped_patch is batch
        source = swarm.source if swarm is not None else private_council
        coordination_review = coordination_scope = swarm_routes = None
        if source is not None:
            if effects is None:
                raise PermissionError("Coordination requires a recorded Darwin turn.")
            coordination_scope = source.recorded_scope()
        if private_council is not None:
            try:
                coordination_review = private_council.review_arguments(arguments)
            except ValueError:
                _emit_outcome(on_outcome, name, False, False)
                raise
        if swarm is not None:
            from llmcore.models import ToolFailure

            from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT_MESSAGE

            if effects.swarm_batch_limit_reached():
                result = tool_failure(SWARM_BATCH_LIMIT_CODE, SWARM_BATCH_LIMIT_MESSAGE)
                _emit_outcome(on_outcome, name, False, False, result, denied=True)
                return ToolFailure(SWARM_BATCH_LIMIT_MESSAGE, kind=SWARM_BATCH_LIMIT_CODE)
            if any(key.startswith("_") for key in arguments):
                raise PermissionError("Internal Swarm arguments are unavailable to the model.")
            findings = usage.findings if usage is not None else None
            if findings is not None and findings.target_swarm_followups and not restored_review:
                try:
                    problem = await asyncio.to_thread(findings.check_swarm_followup, arguments)
                except ValueError as exc:
                    problem = str(exc)
                if problem:
                    result = tool_failure("invalid_arguments", problem)
                    _emit_outcome(on_outcome, name, False, False, result)
                    return _rejected_arguments(problem)
            coordination_review, swarm_routes = await swarm.review(arguments)
        hook_checkpoint = checkpoint if (
            checkpoint is not None and checkpoint.record_tool_hooks
            and (
                records_headless_hooks or (policy_read_observation and (record_plain or record_source))
                or not (policy_shell_review or policy_file_review or policy_read_observation)
            )
        ) else None
        reproposal = effects is not None and effects.check(
            name, arguments, reviewed_file_reproposal=(
                native_edit and approvals is not None and metadata["requires_approval"]
                and (restored_review or pending_decision)
            ),
        )

        # Run the local guard before remote moderation or an approval.
        runner = hooks() if hooks is not None else None
        handoff = effects.editor_handoff if effects is not None and (native_edit or batch is not None) else None
        if handoff and (getattr(runner, "has_pre_tool", False) or getattr(runner, "has_post_tool", False)):
            raise PermissionError("Editor-applied edits require a profile without pre-tool or post-tool hooks.")
        if active_check is not None and getattr(runner, "has_pre_tool", False):
            pre_tool = await active_check.check_pre_tool(tool_def, arguments, hooks=runner, risk=risk)
        elif restored_review:
            pre_tool = None
        elif hook_checkpoint is not None and getattr(runner, "has_pre_tool", False):
            pre_tool = approvals.saved_pre_tool() if pending_decision else None
            if pre_tool is None:
                pre_tool = await hook_checkpoint.run_tool_hook(
                    "pre_tool", name, check_pre_tool_hook, runner, name, risk, deepcopy(arguments),
                    settlement=approvals.pre_tool_fields if pending_decision else None,
                )
        else:
            pre_tool = await check_pre_tool_hook(runner, name, risk, deepcopy(arguments)) if runner is not None else None
        if pre_tool is not None and not pre_tool.allowed:
            _emit_outcome(on_outcome, name, False, False, hook=pre_tool.trace_fields("pre_tool"))
            raise RuntimeError(f"Tool '{name}' {pre_tool.denial}")

        # 3. Moderation — never ask a human/policy to approve a call
        # moderation would block anyway.  Fail-safe (enabled + gateway error
        # ⇒ BLOCK) is preserved by the guard's moderate() delegate.
        guard = moderation() if moderation is not None else None
        if guard is not None and not restored_review:
            text = f"{name}({json.dumps(arguments, default=str, sort_keys=True)})"
            decision = await guard.check(text, context="output")
            if not decision.allowed:
                _emit_outcome(on_outcome, name, False, False)
                raise RuntimeError(f"blocked by moderation: {decision.reason}")

        # 4. Approval — the final gate on the EXACT call about to execute.
        execution_arguments = arguments
        preview = None
        patch_plan = None
        editor_offer = None
        active = _host_tool_outcome.get()
        if active is not None and active.name != name:
            active = None
        if metadata["requires_approval"]:
            if active is not None:
                active.event("approval.requested")
            try:
                if approval is None:
                    raise PermissionError(f"Tool '{name}' requires a host approval strategy")
                reviewed = deepcopy(arguments)
                review_options = {}
                if coordination_review is not None:
                    if approvals is None or coordination_scope is None:
                        raise PermissionError("An open recorded coordination scope is required to save approval.")
                    saved = await approvals.prepare_coordination(
                        state, name, arguments, coordination_review, coordination_scope, swarm_routes,
                    )
                    review_options = {"coordination_review": coordination_review, "coordination_decision": saved}
                preview = await approval(tool_def, reviewed, **review_options)
                if reviewed != arguments:
                    raise PermissionError(f"Tool '{name}' arguments changed during approval")
                if policy_shell_review and effects is not None and approvals is not None and name == "run_command":
                    await approvals.prepare_shell(state, tool_def, arguments)
                if (records_headless_edit and effects is not None and approvals is not None and preview is not None
                        and (restored_review or (pending_decision and (
                            grouped_patch or approved_file_image(effects.workspace, preview))))):
                    await approvals.prepare(state, name, arguments, preview)
                if preview is not None:
                    if grouped_patch:
                        decision = "waiting" if records_headless_edit else "approved"
                        if not approvals or (approvals.pending or {}).get("decision") != decision:
                            raise PermissionError("The grouped patch requires an exact recorded approval.")
                        try:
                            patch_plan, current = await asyncio.to_thread(batch.prepare, arguments)
                        except (OSError, ValueError) as exc:
                            raise StaleDarwinFileReview("The approved patch targets changed.") from exc
                        if (preview.files, preview.diff) != (current.files, current.diff):
                            raise StaleDarwinFileReview("The approved patch targets changed.")
                    else:
                        execution_arguments = await _bind_reviewed_edit(tool_def, arguments, preview)
                    if handoff is not None:
                        editor_offer = await asyncio.to_thread(
                            handoff.prepare, name, arguments, preview, patch_plan, approvals.pending if approvals else None,
                        )
                elif handoff is not None:
                    raise PermissionError("Editor handoff requires a complete reviewed file preview.")
            except PermissionError as exc:
                if isinstance(exc, FocusedPatchRejection) and focus_rejection is not None and focus_rejection(name):
                    from llmcore.models import ToolFailure

                    message = str(exc)
                    _emit_outcome(on_outcome, name, False, False, tool_failure(FOCUSED_PATCH_REJECTED, message))
                    return ToolFailure(message, kind=FOCUSED_PATCH_REJECTED)
                if (isinstance(exc, StaleDarwinFileReview) and approvals is not None
                        and approvals.recoverable_file_review
                        and approvals.matches(state, name, arguments, effective=True)):
                    await approvals.invalidate_file_review()
                    return stale_review_result()
                if active is not None:
                    active.event("approval.denied")
                _emit_outcome(on_outcome, name, False, False, denied=True)
                raise
            if active is not None:
                active.event("approval.granted")

        require_authority()
        if usage is not None:
            usage.admit()
        if edit_path is not None and await asyncio.to_thread(
                repeated_workspace_path, path, resolve_edit_path, kind="file",
        ) != edit_path:
            if approvals.recoverable_file_review and approvals.matches(state, name, arguments, effective=True):
                await approvals.invalidate_file_review()
                return stale_review_result()
            raise DarwinStop("approval_changed", "The saved patch path correction is stale. Inspect the worktree.")
        receipt = None
        shell_cwd = None
        shell_approval = None
        file_approval = None
        coordination_action = coordination_snapshot = None
        coordination_post_hook = None
        if source is not None and (coordination_scope is None or source.recorded_scope() != coordination_scope):
            _emit_outcome(on_outcome, name, False, False, denied=True)
            raise PermissionError("The coordination grant closed or changed before dispatch.")
        has_post_hook = getattr(runner, "has_post_tool", False)
        local_post_hook = None
        if (effects is not None and effects.record_due_local_hooks
                and has_post_hook and hook_checkpoint is not None and isinstance(runner, HookRunner)):
            local_post_hook = (risk, runner.post_tool_scope())
        if effects is not None:
            tool_hooks = getattr(runner, "has_pre_tool", False) or has_post_hook
            # Recorded hooks establish the order: the pre-hook settled before
            # the preview and the post-hook starts after the native receipt.
            if approvals is not None:
                shell_cwd = approvals.shell_dispatch_cwd(tool_def, arguments)
                pending = approvals.pending or {}
                if ((native_edit or patch_plan is not None) and (effects.observe_file_edits or editor_offer is not None)
                        and preview is not None
                        and pending.get("kind") == "file" and pending.get("decision") in ("waiting", "approved")):
                    file_approval = pending
                if source is not None and effects.observe_coordination_results:
                    if (approvals.pending or {}).get("kind") == "coordination":
                        coordination_action = approvals.saved_action()
                    elif effects.bind_coordination_at_dispatch and private_council is not None and coordination_scope["automatic"]:
                        coordination_action, coordination_snapshot = approvals.capture_automatic_coordination(state, name, arguments)
                    if coordination_action is not None and has_post_hook and effects.bind_coordination_at_dispatch:
                        coordination_post_hook = risk
            if shell_cwd is not None and effects.observe_shell_results:
                shell_approval = approvals.saved_action()
            if source is not None and effects.bind_coordination_at_dispatch and coordination_action is None:
                raise PermissionError(f"Recorded Darwin tool '{name}' requires its own approved native proposal.")
            closes_approval = approvals is not None and approvals.pending is not None
            link = current_darwin_tool_link(effects.turn_id) if closes_approval and effects.turn_id else None
            file_post_hook = local_post_hook if file_approval is not None and (records_headless_edit or grouped_patch) else None
            if reproposal and (file_approval is None or not approved_file_image(effects.workspace, preview)
                               or (has_post_hook and file_post_hook is None)):
                raise PermissionError("A fresh edit after recovery requires its own recorded file review.")
            receipt = await effects.begin(
                name, arguments, None if editor_offer is not None or (tool_hooks and hook_checkpoint is None) else preview,
                **({"closes_approval": True} if closes_approval else {}),
                **({"reviewed_shell": True} if shell_cwd is not None else {}),
                **({"trace_call": link} if link is not None else {}),
                **({"file_approval": file_approval} if file_approval is not None
                   and (not has_post_hook or file_post_hook is not None) else {}),
                **({"file_post_hook": file_post_hook} if file_post_hook is not None else {}),
                **({"closes_file_decision": True} if records_headless_edit and pending_decision and not closes_approval else {}),
                **({"patch_files": preview.files} if patch_plan is not None and editor_offer is None else {}),
                **({"editor_offer": editor_offer} if editor_offer is not None else {}),
                **({"council_scope": coordination_scope} if private_council is not None else {}),
                **({"swarm_scope": coordination_scope, "swarm_routes": swarm_routes} if swarm is not None else {}),
                **({"coordination_action": coordination_action, "coordination_snapshot": coordination_snapshot,
                    "coordination_post_hook": coordination_post_hook}
                   if coordination_action is not None and (not has_post_hook or coordination_post_hook is not None) else {}),
            )
        if active is not None:
            active.effect_started = True
            active.event("effect.started", hook=pre_tool.trace_fields("pre_tool") if pre_tool is not None else None)
        idempotent_activity = checkpoint.editor_idempotent_activity(name) if checkpoint is not None and idempotent else None
        if idempotent_activity is not None:
            await idempotent_activity("started")
        try:
            with read_path_hint_scope(tool_argument_feedback):
                if private_council is not None:
                    result = await execute_source_tool(
                        private_council, name, execution_arguments, private_council_effect=receipt["private_council"],
                    )
                    state, payload = await effects.council_result(receipt)
                    if state == "delivered":
                        result = {"success": True, "result": payload}
                    elif state == "withheld":
                        from wairu.sessions.private_council import COUNCIL_DELIVERY_WITHHELD_MESSAGE

                        result = tool_failure("council_delivery_withheld", COUNCIL_DELIVERY_WITHHELD_MESSAGE)
                    elif result["success"]:
                        raise DarwinStop("effect_outcome_unknown", effects.review_message(receipt, turn_id=effects.turn_id))
                elif swarm is not None:
                    result = await _run_tool_invocation(
                        lambda: swarm.execute(execution_arguments, receipt["swarm"]), name,
                    )
                    admitted, payload = await effects.swarm_result(receipt)
                    if payload is not None:
                        result = {"success": True, "result": payload}
                    elif admitted:
                        raise DarwinStop("effect_outcome_unknown", effects.review_message(receipt, turn_id=effects.turn_id))
                    else:
                        reason = result.get("error") or (result.get("result") or {}).get("error")
                        result = tool_failure("swarm_not_admitted", reason or "The Swarm did not open a batch.")
                elif receipt is not None and _is_builtin_shell(tool_def) and tool_def.execution_target != "remote":
                    from wairu.plugins.builtin.shell import shell_execution_cwd, shell_exit_receipt, shell_output_sink

                    compiler_prefix = (effects.compiler_prefix_capture()
                                       if shell_cwd is not None and shell_output_sink.get() is None else None)

                    async def record_exit(payload: dict) -> None:
                        approval = shell_approval if not has_post_hook or local_post_hook is not None else None
                        await effects.observe_shell_exit(
                            receipt, payload, **({"approval": approval} if approval is not None else {}),
                            **({"command": arguments["command"]} if shell_cwd is not None else {}),
                            **({"compiler_prefix": compiler_prefix} if compiler_prefix is not None else {}),
                            **({"post_hook": local_post_hook} if local_post_hook is not None else {}),
                        )

                    token = shell_exit_receipt.set(record_exit)
                    cwd_token = shell_execution_cwd.set(shell_cwd) if shell_cwd is not None else None
                    output_token = shell_output_sink.set(compiler_prefix) if compiler_prefix is not None else None
                    try:
                        result = await execute_tool(tool_def, execution_arguments)
                    finally:
                        if output_token is not None:
                            shell_output_sink.reset(output_token)
                        if cwd_token is not None:
                            shell_execution_cwd.reset(cwd_token)
                        shell_exit_receipt.reset(token)
                elif editor_offer is not None:
                    result = await effects.acknowledge_editor_handoff(receipt)
                elif patch_plan is not None:
                    payload = await effects.commit_grouped_patch(receipt, patch_plan)
                    result = {"success": True, "result": payload}
                elif receipt is not None and file_approval is not None and native_edit:
                    from wairu.plugins.patch_files import observe_file_publication, observe_write_images

                    capture = effects.file_undo_capture(receipt, preview) if not tool_hooks else None
                    with observe_file_publication(effects.file_publication(receipt)), observe_write_images(capture):
                        result = await execute_tool(tool_def, execution_arguments)
                elif active_check is not None:
                    result = await active_check.execute_approved_shell(
                        tool_def, execution_arguments, hooks=runner, risk=risk,
                    )
                elif record_plain:
                    from wairu.plugins.builtin.shell import track_text_read

                    with track_text_read():
                        result = await execute_tool(tool_def, execution_arguments)
                else:
                    result = await execute_tool(tool_def, execution_arguments)
            structured = result.get("result")
            if edit_path is not None:
                result["edit_path_corrected"] = True
                if isinstance(structured, dict):
                    structured["edit_path_resolution"] = {"requested_path": path, "path": edit_path}
            if receipt is not None and editor_offer is None:
                await effects.settle(
                    receipt, result,
                    **({"file_approval": file_approval, "post_hook": local_post_hook}
                       if file_approval is not None and local_post_hook is not None else {}),
                )
        except asyncio.CancelledError:
            _emit_outcome(on_outcome, name, True, False, unconfirmed=True,
                          effect=receipt["id"] if source is not None and receipt is not None else None)
            raise
        returned = bool(result.get("success"))
        ok = tool_outcome_ok(name, result)
        if idempotent_activity is not None:
            await idempotent_activity("succeeded" if ok else "failed")
        if read_paths:
            result["read_path_corrections"] = len(read_paths)
            if isinstance(structured, dict):
                structured["read_path_resolution"] = read_paths
        if returned and isinstance(structured, dict) and (
            (native_edit and isinstance(structured.get("revision"), str)) or batch is not None
        ):
            invalidate_reads = getattr(_workspace_state.get(), "invalidate_workspace_reads", None)
            if callable(invalidate_reads):
                invalidate_reads()

        # 6. Record the raw structured result (F9) BEFORE the observational
        # post_tool hook — llmcore stringifies/truncates the return value,
        # so this is the one place the dict shape still exists.
        if returned and recorder is not None:
            try:
                recorder(name, structured)
            except Exception as exc:  # pragma: no cover - telemetry only
                logger.debug("Darwin tool result recorder failed: %s", exc)

        # 7. post_tool — observational; exit code and failures ignored.
        post_tool = None
        defer_read_hook = (active is not None and has_post_hook and pending_decision and approvals.retains_read(name)
                           and usage.read_observation is not None and hook_checkpoint is not None)

        def publish_outcome(hook):
            _emit_outcome(on_outcome, name, True, ok, result,
                          effect=receipt["id"] if source is not None and receipt is not None else None,
                          hook=hook.trace_fields("post_tool") if hook is not None else None)

        try:
            payload = {**result, "success": ok}
            if defer_read_hook:
                async def finish_read_hook(read_state, action, normalized, plain):
                    outcome = None
                    try:
                        if not ok and not normalized.is_error:
                            normalized = normalized.model_copy(update={"is_error": True})
                        outcome = await usage.read_observation.run_post_hook(
                            read_state, action, normalized, plain=plain, hooks=runner, risk=risk,
                            payload=payload, effects=hook_checkpoint,
                        )
                    finally:
                        publish_outcome(outcome)

                active.read_post_hook = finish_read_hook
            elif active_check is not None and active_check.post_hook_job is not None:
                post_tool = await active_check.finish_post_hook(runner, structured)
            elif hook_checkpoint is not None and has_post_hook:
                from wairu.sessions.darwin_effects import LOCAL_POST_HOOK

                local_observation = {}
                settlement = None
                started_fields = None
                settled_fields = None
                if shell_approval is not None:
                    local_observation = effects.observed_shell_fields(receipt, shell_approval)
                elif file_approval is not None:
                    local_observation = effects.observed_file_fields(receipt, file_approval)
                elif coordination_post_hook is not None:
                    settled_fields = {"pending_coordination_post_hook": None}
                elif coordination_action is not None:
                    def settlement(_):
                        return effects.observed_coordination_fields(receipt, coordination_action, result)
                if local_observation:
                    started_fields = {LOCAL_POST_HOOK: local_observation}
                    settled_fields = effects.local_hook_settlement(local_observation)
                post_tool = await hook_checkpoint.run_tool_hook(
                    "post_tool", name, observe_post_tool_hook, runner, name, risk, payload,
                    settlement=settlement, started_fields=started_fields, settled_fields=settled_fields,
                )
            else:
                post_tool = await observe_post_tool_hook(runner, name, risk, payload)
        finally:
            if not defer_read_hook:
                publish_outcome(post_tool)
        if active is not None and ok and record_source:
            active.source_read = True
        if active is not None and ok and record_plain:
            from wairu.plugins.builtin.shell import LocalTextRead

            if type(structured) is LocalTextRead:
                active.plain_source = {"path": str(structured.source), "expected_revision": structured.revision}
        if swarm is not None and returned:
            from wairu.sessions.swarm_parent import darwin_swarm_tool_return

            return darwin_swarm_tool_return(structured)
        if name in SWARM_ARCHIVE_READERS and ok and record_source:
            return json.dumps(structured, ensure_ascii=False)
        if ok or shell_detached(name, result):
            return structured
        if not returned:
            raise RuntimeError(result.get("error") or f"Tool {name} failed")
        if isinstance(structured, dict) and structured.get("error"):
            return structured

        # Include shell and structured diagnostics in OBSERVE's failure text.
        details = shell_result_summary(name, result)
        error = f"Tool '{name}' reported failure"
        if "exit_code" in details:
            error = f"Command {shell_exit_label(details)}"
        elif "state" in details:
            error = f"Command {details['state']}"
        guidance = effects.shell_source_read_feedback(receipt) if shell_cwd is not None else {}
        return {"error": error, "ok": False, **details, **guidance, "result": structured}

    return handler


# ---------------------------------------------------------------------------
# Tool bridging (shared metadata/upsert helpers + REPL-side registration)
# ---------------------------------------------------------------------------


def darwin_tool_metadata(tool_def: Any) -> dict[str, Any]:
    """Build host metadata for llmcore tool inventories from a Wairu tool."""
    metadata: dict[str, Any] = {
        "source": "wairu.plugin",
        "requires_approval": bool(getattr(tool_def, "requires_approval", False)),
        "risk_level": str(getattr(tool_def, "risk_level", "unknown")),
    }
    # W3: the runtime rune this tool registered as (RuneCatalog stamp).
    rune_id = getattr(tool_def, "rune_id", None)
    if rune_id:
        metadata["rune_id"] = str(rune_id)
    owasp = getattr(tool_def, "owasp", None)
    if owasp:
        metadata["owasp"] = [str(item) for item in owasp]
    permissions = getattr(tool_def, "permissions", None)
    if permissions:
        metadata["permissions"] = [str(item) for item in permissions]
    execution_target = getattr(tool_def, "execution_target", None)
    if execution_target:
        metadata["execution_target"] = str(execution_target)
    tags = getattr(tool_def, "tags", None)
    if tags:
        metadata["tags"] = [str(item) for item in tags]
    return metadata


def darwin_tool_inventory_metadata(tool_def: Any) -> dict[str, Any]:
    """Add prompt-only guidance outside the tool's recorded authority."""
    metadata = darwin_tool_metadata(tool_def)
    if tool_def.name == "read_file_ranges":
        from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT, FilesPlugin

        if getattr(tool_def.handler, "__func__", None) is FilesPlugin.read_file_ranges:
            metadata["planning_guidance"] = (
                f"Read up to {READ_FILE_RANGES_LIMIT} ranges per call. Keep revisions and exact edit lines. "
                "Use numbered ranges or supported symbols. An anchor alone returns only its matching line."
            )
    elif tool_def.name == "patch_files":
        from wairu.sessions.batch_patch import bound_patch

        if bound_patch(tool_def) is not None:
            metadata["planning_guidance"] = (
                "Review several edits in one call. Each existing file needs its path, its read revision as "
                "expected_revision, and edits with unique old and new text."
            )
    return metadata


def upsert_darwin_tool(
    tool_manager: Any,
    tool: Any,
    implementation_key: str,
    implementation: Any,
    metadata: Optional[dict[str, Any]] = None,
) -> bool:
    """Insert or replace a tool definition in llmcore's ToolManager."""
    register_runtime_tool = getattr(tool_manager, "register_runtime_tool", None)
    if callable(register_runtime_tool):
        try:
            register_runtime_tool(
                tool,
                implementation_key,
                implementation,
                metadata=metadata,
            )
        except TypeError:
            register_runtime_tool(tool, implementation_key, implementation)
        return True

    definitions = getattr(tool_manager, "_tool_definitions", None)
    implementation_map = getattr(tool_manager, "_implementation_map", None)
    if not isinstance(definitions, list) or not isinstance(implementation_map, dict):
        return False

    for index, existing in enumerate(definitions):
        if getattr(existing, "name", None) == tool.name:
            definitions[index] = tool
            break
    else:
        definitions.append(tool)

    implementation_map[tool.name] = implementation_key
    metadata_map = getattr(tool_manager, "_tool_metadata", None)
    if isinstance(metadata_map, dict):
        if metadata:
            metadata_map[tool.name] = dict(metadata)
        else:
            metadata_map.pop(tool.name, None)
    return True


def register_plugin_tools(
    manager: Any,
    wairu_tools: Sequence[Any],
    *,
    impl_key_prefix: str,
    make_handler: Callable[[Any], Any],
    rune_catalog: Optional[Any] = None,
) -> int:
    """Bridge Wairu plugin tools into a Darwin manager's ToolManager.

    Mirrors ``AutonomousSession._register_darwin_plugin_tools`` for callers
    that own their approval/hook policy (e.g. the REPL): ``make_handler``
    receives each Wairu tool definition and returns the async llmcore
    implementation (which is expected to enforce approval and F3 hooks).

    W3 seam: when a :class:`~wairu.plugins.rune_catalog.RuneCatalog` is
    given, catalog policy (rune_id + requires_approval/risk_level/owasp) is
    stamped onto the definitions BEFORE handlers/metadata are built, so the
    Darwin engine enforces the same rune-carried policy as the dispatcher.

    Returns:
        Number of tools registered (0 on any unavailability).
    """
    tool_manager = getattr(manager, "_tool_manager", None)
    if tool_manager is None or not wairu_tools:
        return 0

    if rune_catalog is not None:
        try:
            wairu_tools = rune_catalog.apply_catalog_policy(list(wairu_tools))
        except Exception as e:
            logger.warning("Rune catalog policy stamp failed (darwin bridge): %s", e)

    try:
        from llmcore.agents.tools import register_implementations

        from wairu.sessions.tool_dispatch import convert_tools_to_llmcore

        llmcore_tools = convert_tools_to_llmcore(list(wairu_tools))
        implementations: dict[str, Any] = {}
        registrations = []
        for wairu_tool, llmcore_tool in zip(wairu_tools, llmcore_tools, strict=False):
            impl_key = f"{impl_key_prefix}.{wairu_tool.name}.{id(wairu_tool.handler)}"
            implementation = make_handler(wairu_tool)
            implementations[impl_key] = implementation
            registrations.append(
                (llmcore_tool, impl_key, implementation, darwin_tool_inventory_metadata(wairu_tool))
            )

        register_implementations(implementations)

        registered = 0
        for llmcore_tool, impl_key, implementation, metadata in registrations:
            if upsert_darwin_tool(tool_manager, llmcore_tool, impl_key, implementation, metadata):
                registered += 1
        return registered
    except Exception as e:
        logger.warning("Darwin plugin tool bridge skipped: %s", e)
        return 0


__all__ = [
    "ApprovalStrategy",
    "build_darwin_tool_handler",
    "cognitive_cycle_of",
    "darwin_tool_metadata",
    "normalize_streaming_update",
    "prepare_streaming_state",
    "record_darwin_usage",
    "register_plugin_tools",
    "stream_cognitive_updates",
    "streaming_available",
    "terminal_mode_from_termination_reason",
    "upsert_darwin_tool",
    "usage_records_from_iterations",
]
