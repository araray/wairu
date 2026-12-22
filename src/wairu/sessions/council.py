"""Independent council ballots and sealed, facilitator-directed review rounds."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import sqlite3
import uuid
from collections import Counter, deque
from contextlib import AsyncExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from wairu.router import EFFORTS
from wairu.sessions.coding_pool import CodingPool, checked_destination
from wairu.sessions.council_blind import (
    BLIND_SWARM_PROTOCOL,
    CHECKED_BLIND_BALLOTS_PROTOCOLS,
    CHECKED_PASSAGE_LINES_PROTOCOL,
    CHECKED_RESULT_VALUES_PROTOCOL,
    LINKED_BLIND_SWARM_PROTOCOL,
    LINKED_BLIND_SWARM_PROTOCOLS,
    NUMBERED_CHECKED_PROTOCOLS,
    SCOPED_BLIND_BALLOTS_PROTOCOL,
    blind_material,
    finding_origins,
    finding_source_links,
    scoped_linked_ballots,
    validate_blind_swarm,
)
from wairu.sessions.council_catalog import VLLM_IDENTITY, VLLM_IDENTITY_POLICY, attach_vllm_identity, vllm_council_catalogs
from wairu.sessions.council_findings import (
    checked_link_key,
    checked_links,
    has_checked_grants,
    has_checked_values,
    validate_checked_grants,
)
from wairu.sessions.council_memo import format_citation_rejection
from wairu.sessions.council_openai_response import (
    CouncilOpenAIResponse, council_openai_policy, council_response_recorder, recover_council_openai,
    stored_council_opening, stored_council_requests,
)
from wairu.sessions.council_decision import (
    MAX_COUNCIL_ROUNDS,
    READ_TRANSPORT_TIMEOUT,
    STABLE_ROUND_STOP,
    TRANSPORT_FAILURE_STOP,
    active_seats,
    all_seat_connections_failed,
    council_quorum,
    decision_stage,
    method_calls,
    method_rounds,
    quorum_diversity,
    ranked_dispatch_refused,
    record_method_outcome,
    stable_round_evidence,
    terminal_seal,
    validate_method_inputs,
    voting_support,
)
from wairu.sessions.council_engine import darwin_ballot
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.council_evidence_requests import ASSESSMENTS, REQUEST_PROTOCOL, parse_requests
from wairu.sessions.council_review import (
    BALLOT_RETRY_VERSION,
    CITATION_COVERAGE_VERSION,
    CITATION_COUNCIL_VERSION,
    FACILITATOR_ORDER_VERSION,
    FINDING_COUNCIL_VERSION,
    FINDING_POOL_COUNCIL_VERSION,
    REQUEST_BUDGET_WAIT,
    LATEST_KNOWLEDGE_VERSION,
    LIVE_VERSION,
    MANAGED_OPENROUTER_STREAM_TRANSPORT,
    MANAGED_OPENROUTER_STREAM_VERSION,
    MANAGED_OPENROUTER_VERSION,
    ORDERED_VERSION,
    POOLED_STREAM_TRANSPORT,
    POOLED_STREAM_VERSION,
    PROFILED_POOL_WORKTREE_VERSION,
    PROFILED_WORKTREE_VERSION,
    QUORUM_COUNCIL_VERSION,
    SCHEDULED_STREAM_TRANSPORT,
    SCHEDULED_STREAM_VERSION,
    WORKFLOW_COUNCIL_VERSION,
    WORKFLOW_POOL_COUNCIL_VERSION,
    CouncilReview,
)
from wairu.sessions.council_roles import facilitator_system as render_facilitator_system
from wairu.sessions.council_roles import voter_roles, voter_system
from wairu.sessions.council_research import research_protocol
from wairu.sessions.council_search import check_search_grants
from wairu.sessions.council_sources import (
    CITATION_OFFSET_POLICY, GIT_REVISIONS_PROTOCOL, GIT_REVISIONS_SCHEMA, MIXED_SCHEMA, RATIONALE_CITATION_POLICY,
    MAX_BALLOT_CITATIONS, REQUIRED_RATIONALE_POLICY, WORKSPACE_SCHEMA, WORKSPACE_SOURCE_PROTOCOL, CitationRejection, bind_citations,
    granted_references, mixed_sources,
    citation_line_fields, passage_commits, passage_type,
    missing_rationale_passages, rationale_citations, require_citation_sources, scoped_ballots, scoped_material,
    source_origin, verify_rationale_citations,
)
from wairu.sessions.council_usage import (
    OUTPUT_BUDGET_EXCEEDED,
    CouncilUsageObservation,
    council_budget_snapshot,
    council_owner_prefix,
    council_request_owner,
    measured_output_overrun,
)
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest, default_journal, drain_write
from wairu.sessions.participant_engine import AdviceReplayConflict, participant_engine
from wairu.sessions.provider_failure import provider_failure_metadata
from wairu.sessions.recorded_provider import (
    DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE, batch_provider_checkpoints, observe_provider_options, record_provider_outcomes,
)
from wairu.sessions.spending import (
    BUDGET_ADMISSION_BUSY,
    BudgetGuard, BudgetLedger, budget_denial, council_budget_output_limit, openrouter_accounting_scope, require_guarded_chat,
)
from wairu.sessions.swarm_routes import canonical_worker_route, pool_grant, split_worker_route, worker_grant
from wairu.sessions.swarm_scheduling import MemberSchedule, RouteScheduler, ScheduleDeadline, SchedulePaused
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.trace_catalog import index_council_capture
from wairu.sessions.workflow_council_binding import (
    WORKFLOW_EVIDENCE_GUIDANCE, require_council_open, require_parent,
)
from wairu.sessions.workflow_parent import workflow_start_receipts
from wairu.sessions.worktree_advice import WORKTREE_REVIEW_SCHEMA, focused_review_view, reviewer_prompts_digest

_DARWIN_OPTIONS = {"iterations": "darwin_max_iterations", "attempts": "darwin_max_model_attempts",
                   "planning": "darwin_planning_mode"}


def _darwin_limits(settings=None):
    values = dict(settings or {})
    missing = set(_DARWIN_OPTIONS.values()) - values.keys()
    if missing:
        from wairu.config import load_default_config

        default = load_default_config()["wairu"]["council"]
        values.update({key: default[key] for key in missing})
    if any(type(values[key]) is not int or values[key] < 1 for key in (
        "darwin_max_iterations", "darwin_max_model_attempts",
    )):
        raise ValueError("Darwin Council iterations and attempts must be positive integers")
    if values["darwin_planning_mode"] not in ("always", "first", "complex_only", "on_failure"):
        raise ValueError("Choose Darwin planning mode always, first, complex_only or on_failure")
    return values


@dataclass(frozen=True)
class Seat:
    name: str
    provider: str | None
    model: str | None
    instance: str | None = None
    adapter: str | None = None
    pool_name: str | None = None
    pool: CodingPool | None = None
    destination_revision: str | None = None
    effort: str | None = None
    listed_effort: bool = False
    openrouter_quote: dict | None = None
    engine: str = "lite"
    engine_limits: dict | None = None
    engine_descriptor: dict | None = None

    def __post_init__(self):
        if self.engine not in ("lite", "darwin"):
            raise ValueError("Choose lite or darwin for a Council seat engine")
        if self.engine == "darwin":
            if self.pool_name:
                raise ValueError("Darwin Council seats require a single pinned route")
            if self.engine_limits is not None and (
                not isinstance(self.engine_limits, dict) or self.engine_limits.keys() - _DARWIN_OPTIONS.values()
            ):
                raise ValueError("Invalid Darwin Council limits")
            object.__setattr__(self, "engine_limits", _darwin_limits(self.engine_limits))
            if self.engine_descriptor is not None and not isinstance(self.engine_descriptor, dict):
                raise ValueError("Invalid Darwin Council engine descriptor")
        elif self.engine_limits is not None or self.engine_descriptor is not None:
            raise ValueError("Darwin limits and descriptors require a Darwin Council seat")
        if self.effort is not None and (self.pool_name or self.effort not in EFFORTS):
            raise ValueError("Reasoning effort requires a direct council route and a supported level")
        if type(self.listed_effort) is not bool or (self.listed_effort and not (self.effort and self.instance and self.adapter)):
            raise ValueError("Listed council effort requires a pinned OpenRouter route")
        if self.openrouter_quote is not None:
            from llmcore.providers.openrouter_spending import OpenRouterTextQuote

            quote = OpenRouterTextQuote.from_record(self.openrouter_quote)
            if (self.pool_name or self.effort != getattr(quote, "reasoning_effort", None)
                    or (self.provider, self.model) != (quote.configured_instance, quote.model)):
                raise ValueError("Managed OpenRouter spending requires its exact configured route and quoted effort")

    @property
    def target(self) -> str:
        return (f"pool:{self.pool_name}" if self.pool_name else
                worker_grant(self.provider, self.model, self.effort).replace("/", ":", 1))

    @property
    def route_spec(self) -> str:
        if self.pool_name:
            return f"pool:{self.pool_name}"
        route = worker_grant(self.provider, self.model, self.effort)
        if self.engine == "darwin":
            parameters = "&".join(f"{option}={self.engine_limits[key]}" for option, key in _DARWIN_OPTIONS.items())
            route += ("&" if self.effort else "?") + f"engine=darwin&{parameters}"
        return route

    @property
    def model_calls(self) -> int:
        return 1 + self.engine_limits["darwin_max_model_attempts"] if self.engine == "darwin" else 1

    def request_options(self) -> dict:
        if self.pool:
            return {"pool": self.pool.name}
        target, separator, parameters = self.target.partition("?")
        if self.instance:
            target += f"#{self.instance}"
        if self.openrouter_quote:
            return {"target": target}
        options: dict = {"target": target + ("" if self.listed_effort else separator + parameters)}
        if self.listed_effort:
            options["reasoning_effort"] = self.effort
        if self.adapter == "deepseek" and self.effort not in (None, "none"):
            options["thinking"] = {"type": "enabled"}
        return options

    def record(self) -> dict:
        record = asdict(self)
        if not self.pool_name:
            record.pop("pool_name")
            record.pop("pool")
        if self.destination_revision is None:
            record.pop("destination_revision")
        if self.effort is None:
            record.pop("effort")
        if not self.listed_effort:
            record.pop("listed_effort")
        if self.openrouter_quote is None:
            record.pop("openrouter_quote")
        if self.engine == "lite":
            for name in ("engine", "engine_limits", "engine_descriptor"):
                record.pop(name)
        return record

    @classmethod
    def from_record(cls, record: dict) -> Seat:
        if "pool_name" not in record and "pool" not in record:
            return cls(**record)
        seat = cls.from_spec(f"{record['name']}=pool:{record.get('pool_name') or ''}")
        seat = replace(seat, pool=CodingPool.from_record(seat.pool_name, record.get("pool")))
        if seat.record() != record:
            raise ValueError("Invalid recorded council pool")
        return seat

    def pin(
        self, llm, output_limit: int | None, *, guarded_stream: bool = False, bind_destinations: bool | None = False,
        live_efforts: dict | None = None, retain_direct_phases: bool = False,
    ) -> Seat:
        from llmcore.exceptions import ConfigError

        from wairu.credentials import unavailable_route_error

        descriptor = self.engine_descriptor
        if self.engine == "darwin":
            describe = getattr(llm, "describe_hosted_advice_engine", None)
            direct_replay = retain_direct_phases and callable(describe) and "replayable" in inspect.signature(describe).parameters
            replayable = (descriptor.get("recovery") == "phase_prefix" if descriptor is not None
                          else bool(self.openrouter_quote or direct_replay))
            available = participant_engine(
                llm, self.engine, replayable=replayable,
                reflect_initial_context=descriptor.get("reflect_initial_context", False) if descriptor is not None else None,
            )
            if descriptor is not None and descriptor != available:
                raise ValueError(f"Darwin engine changed since Council seat {self.name!r} was admitted")
            descriptor = available
        if self.pool_name:
            if (
                not guarded_stream or output_limit is None
                or getattr(llm, "supports_guarded_chat_pools", False) is not True
            ):
                raise ValueError("Council pools require --budget, --guarded-stream and llmcore guarded pool support")
            return replace(self, pool=CodingPool.preview(llm, self.pool_name, output_limit,
                                                        bind_destinations=bool(bind_destinations)))
        preview = getattr(llm, "preview_chat_target", None)
        if not callable(preview):
            raise ValueError("Configured council presets require llmcore target preview")
        if self.openrouter_quote and guarded_stream and getattr(llm, "supports_managed_openrouter_streams", False) is not True:
            raise ValueError("This llmcore build cannot stream a managed OpenRouter quote")
        try:
            resolved = preview(
                f"{self.provider}:{self.model}#{self.provider}",
                guarded_output_tokens=None if self.openrouter_quote else output_limit,
                **({"guarded_stream": True} if guarded_stream and not self.openrouter_quote else {}),
            )
        except ConfigError as exc:
            if problem := unavailable_route_error(llm, self.provider, exc):
                raise problem from None
            raise ValueError(str(exc)) from exc
        if not resolved.instance or not resolved.provider or resolved.model != self.model:
            raise ValueError(f"Cannot pin council route {self.target}")
        listed_effort = self.listed_effort
        if self.effort is not None and not self.openrouter_quote:
            from wairu.repl.route_picker import model_effort_choices

            choices = model_effort_choices(llm, resolved.instance, self.model)
            route = resolved.instance, self.model
            if listed_effort or (self.effort not in choices and route in (live_efforts or {})):
                advertised = (live_efforts or {}).get(route)
                choices = model_effort_choices(llm, resolved.instance, self.model, advertised=advertised or ())
                listed_effort = True
            if self.effort not in choices:
                raise ValueError(f"Choose an effort supported by {resolved.instance}:{self.model} ({', '.join(choices)}).")
        revision = None
        if self.openrouter_quote:
            if (resolved.instance != self.openrouter_quote["configured_instance"]
                or self.openrouter_quote["output_limit"] != output_limit):
                raise ValueError("Managed OpenRouter requires its configured instance and quoted output limit")
            revision = checked_destination(llm, resolved.spec())
        elif self.engine == "darwin" or bind_destinations:
            revision = checked_destination(llm, resolved.spec())
        elif bind_destinations is None:
            # A mixed unbudgeted roster can still use adapters without revisions.
            destination = llm.preview_chat_destination(resolved.spec())
            revision = destination.revision if destination.status == "resolved" else None
        return replace(self, instance=resolved.instance, adapter=resolved.provider, destination_revision=revision,
                       listed_effort=listed_effort, engine_descriptor=descriptor)

    def destination_bindings(self) -> dict[str, str]:
        if self.pool:
            return self.pool.destination_bindings()
        if self.destination_revision:
            return {f"{self.adapter}:{self.model}#{self.instance}": self.destination_revision}
        return {}

    def model_identity(self) -> tuple[str | None, str | None]:
        if self.openrouter_quote:
            return "openrouter", self.openrouter_quote.get("canonical_model") or self.model
        return self.adapter, self.model

    @classmethod
    def from_spec(cls, spec: str, *, settings=None) -> Seat:
        name, _, route = spec.partition("=")
        if re.fullmatch(r"[\w.-]+", name) and route:
            if pool := pool_grant(route):
                return cls(name, None, None, pool_name=pool)
            base, sep, query = route.partition("?")
            params = {}
            for field in query.split("&") if sep else ():
                key, equals, value = field.partition("=")
                if not equals or not value or key in params or key not in {"effort", "engine", *_DARWIN_OPTIONS}:
                    raise ValueError(f"Invalid Council seat parameter {field!r}")
                params[key] = value
            effort = params.pop("effort", None)
            engine = params.pop("engine", "lite")
            provider, model, _ = split_worker_route(canonical_worker_route(base))
            limits = None
            if engine == "darwin":
                limits = {key: settings[key] for key in _DARWIN_OPTIONS.values() if settings and key in settings}
                for key, value in params.items():
                    if key != "planning" and not re.fullmatch(r"[0-9]+", value):
                        raise ValueError(f"Council seat {key} must be a positive integer")
                    limits[_DARWIN_OPTIONS[key]] = value if key == "planning" else int(value)
            elif params:
                raise ValueError("Council seat iterations, attempts and planning require engine=darwin")
            return cls(name, provider, model, effort=effort, engine=engine, engine_limits=limits)
        raise ValueError("Use NAME=PROVIDER:MODEL[?engine=darwin] or NAME=pool:NAME for each Council seat")


_LEGACY_OUTPUT_TOKENS = 1200
LEGACY_COUNCIL_PARALLEL = 3


def council_parallelism(value=None, *, settings=None):
    if value is None:
        from wairu.config import load_default_config

        value = (settings or {}).get("max_parallel", load_default_config()["wairu"]["council"]["max_parallel"])
    if type(value) is not int or value < 1:
        raise ValueError("Council max_parallel must be a positive integer")
    return value


def council_generation_policy(max_output_tokens=None, count_reasoning_tokens=None, reasoning_tokens=None,
                              context_preflight=None, structured_ballots=None, line_citations=None, *, settings=None,
                              constrain_line_citations=None, strict_numbered_ballots=None,
                              reserve_output_context=None, refit_output_on_context_refusal=None,
                              tokenizer_seat_time_fraction=None,
                              prior_ballot_field_bytes=None, peer_ballot_field_bytes=None, facilitator_ballot_field_bytes=None,
                              shared_ballot_budget_bytes=None,
                              include_prior_ballot_tally=None, deduplicate_citations=None, fit_model_output=None,
                              require_citations=False, require_quote_citation_array=None, correct_citation_entries=None,
                              include_prior_citation_feedback=None, citation_feedback_version=None,
                              include_prior_output_feedback=None, output_feedback_version=None,
                              ballot_field_chars=None, ballot_max_citations=None,
                              constrain_finding_lines=None, constrain_question_quotes=None, verified_reply_max_bytes=None,
                              stop_on_transport_failure=None, enforce_output_budget=None, hold_read_timeouts=None,
                              stop_after_stable_rounds=None, output_budget_fit=None, fit_darwin_advice=None):
    from wairu.config import load_default_config

    defaults = load_default_config()["wairu"]["council"]
    configured = {**defaults, **(settings or {})}
    if output_budget_fit is None and settings is not None:
        output_budget_fit = configured["output_budget_fit"]
    if output_budget_fit is not None and output_budget_fit not in ("answer_first", "proportional"):
        raise ValueError("Council output_budget_fit must be answer_first or proportional")
    if enforce_output_budget is None and settings is not None:
        enforce_output_budget = configured["enforce_output_budget"]
    if enforce_output_budget is not None and type(enforce_output_budget) is not bool:
        raise ValueError("Council enforce_output_budget must be boolean")
    if stop_on_transport_failure is None:
        stop_on_transport_failure = settings is not None and configured["stop_on_transport_failure"]
    if type(stop_on_transport_failure) is not bool:
        raise ValueError("Council stop_on_transport_failure must be boolean")
    stable_rounds = 0 if stop_after_stable_rounds is None else stop_after_stable_rounds
    if type(stable_rounds) is not int or stable_rounds < 0 or stable_rounds == 1:
        raise ValueError("Council stop_after_stable_rounds must be zero or at least two")
    if hold_read_timeouts is None:
        hold_read_timeouts = configured["hold_read_timeouts"]
    if type(hold_read_timeouts) is not bool:
        raise ValueError("Council hold_read_timeouts must be boolean")
    output = configured["max_output_tokens"] if max_output_tokens is None else max_output_tokens
    reasoning = configured["reasoning_tokens"] if reasoning_tokens is None else reasoning_tokens
    count = configured["count_reasoning_tokens"] if count_reasoning_tokens is None else count_reasoning_tokens
    preflight = configured["context_preflight"] if context_preflight is None else context_preflight
    if fit_darwin_advice is None:
        fit_darwin_advice = settings is not None and configured["fit_darwin_advice"]
    if type(fit_darwin_advice) is not bool:
        raise ValueError("Council fit_darwin_advice must be boolean")
    if tokenizer_seat_time_fraction is None and settings is not None:
        tokenizer_seat_time_fraction = configured["tokenizer_seat_time_fraction"]
    if tokenizer_seat_time_fraction is not None and (
        type(tokenizer_seat_time_fraction) not in (int, float) or not 0 <= tokenizer_seat_time_fraction < 1
    ):
        raise ValueError("Council tokenizer_seat_time_fraction must be a number from zero up to, but excluding, one")
    structured = structured_ballots
    if structured is None:
        # Callers without settings also validate saved policies. A missing
        # field there represents the original prompt-only admission.
        structured = configured["structured_ballots"] if settings is not None else False
    if isinstance(structured, list) and structured and all(
        isinstance(name, str) and re.fullmatch(r"[\w.-]+", name) for name in structured
    ) and len(set(structured)) == len(structured):
        structured = sorted(structured)
    elif type(structured) is not bool and structured != "auto":
        raise ValueError("Council structured_ballots must be a boolean, auto or a list of distinct seat names")
    lines = configured["line_citations"] if line_citations is None else line_citations
    if ballot_field_chars is None:
        ballot_field_chars = configured["ballot_field_chars"] if settings is not None else 0
    if ballot_max_citations is None:
        ballot_max_citations = configured["ballot_max_citations"] if settings is not None else 0
    constrain = constrain_line_citations
    if constrain is None:
        # Journal replay also calls this function. An older admission without
        # the explicit setting must keep its original decoder schema.
        constrain = settings is not None and configured["constrain_line_citations"]
    if strict_numbered_ballots is None:
        strict_numbered_ballots = settings is not None and configured["strict_numbered_ballots"]
    if constrain_finding_lines is None:
        constrain_finding_lines = settings is not None and configured["constrain_finding_lines"]
    if constrain_question_quotes is None:
        constrain_question_quotes = settings is not None and configured["constrain_question_quotes"]
    if verified_reply_max_bytes is None:
        verified_reply_max_bytes = configured["verified_reply_max_bytes"] if settings is not None else 0
    if type(verified_reply_max_bytes) is not int or not 0 <= verified_reply_max_bytes < 2**31:
        raise ValueError("Council verified_reply_max_bytes must be a non-negative 32-bit integer")
    reserve = reserve_output_context
    if reserve is None:
        reserve = settings is not None and configured["reserve_output_context"]
    refit = refit_output_on_context_refusal
    if refit is None:
        refit = settings is not None and configured["refit_output_on_context_refusal"]
    prior_bytes = prior_ballot_field_bytes
    if prior_bytes is None:
        prior_bytes = configured["prior_ballot_field_bytes"] if settings is not None else 0
    tally = include_prior_ballot_tally
    if tally is None:
        tally = settings is not None and configured["include_prior_ballot_tally"]
    feedback = include_prior_citation_feedback
    if feedback is None:
        feedback = settings is not None and configured["include_prior_citation_feedback"]
    if citation_feedback_version is None and feedback and settings is not None:
        citation_feedback_version = 2
    if citation_feedback_version is not None and (
        type(citation_feedback_version) is not int or citation_feedback_version != 2 or not feedback
    ):
        raise ValueError("Invalid Council citation feedback version")
    output_feedback = include_prior_output_feedback
    if output_feedback is None:
        output_feedback = settings is not None and configured["include_prior_output_feedback"]
    # Older admissions keep their original seat briefs when resumed.
    if output_feedback_version is None and settings is not None and output_feedback and (
        ballot_field_chars or ballot_max_citations
    ):
        output_feedback_version = 2
    if output_feedback_version is not None and (
        type(output_feedback_version) is not int or output_feedback_version != 2 or not output_feedback
        or not (ballot_field_chars or ballot_max_citations)
    ):
        raise ValueError("Invalid Council output feedback version")
    deduplicate = deduplicate_citations
    if deduplicate is None:
        deduplicate = settings is not None and configured["deduplicate_citations"]
    fit_model = settings is not None if fit_model_output is None else fit_model_output
    quote_array = require_quote_citation_array
    if quote_array is None:
        quote_array = require_citations and configured["require_quote_citation_array"]
    correct_entries = correct_citation_entries
    if correct_entries is None:
        correct_entries = require_citations and configured["correct_citation_entries"]
    if type(output) is not int or output < 1 or type(reasoning) is not int or reasoning < 1:
        raise ValueError("Council token limits must be positive integers")
    if any(type(value) is not bool for value in (
        count, preflight, lines, constrain, reserve, refit, tally, deduplicate, fit_model, quote_array, correct_entries,
        feedback, output_feedback, constrain_finding_lines, constrain_question_quotes, strict_numbered_ballots,
    )):
        raise ValueError("Council generation policy switches must be boolean")
    if type(prior_bytes) is not int or prior_bytes < 0:
        raise ValueError("Council prior_ballot_field_bytes must be a non-negative integer")
    sharing = {}
    for name, cap in (("peer_ballot_field_bytes", peer_ballot_field_bytes),
                      ("facilitator_ballot_field_bytes", facilitator_ballot_field_bytes),
                      ("shared_ballot_budget_bytes", shared_ballot_budget_bytes)):
        if cap is None and settings is not None:
            cap = configured[name]
        if cap is not None:
            if type(cap) is not int or cap < 0:
                raise ValueError(f"Council {name} must be a non-negative integer")
            sharing[name] = cap
    if type(ballot_field_chars) is not int or not 0 <= ballot_field_chars < 2**31:
        raise ValueError("Council ballot_field_chars must be a non-negative 32-bit integer")
    if type(ballot_max_citations) is not int or not 0 <= ballot_max_citations <= MAX_BALLOT_CITATIONS:
        raise ValueError(f"Council ballot_max_citations must be between 0 and {MAX_BALLOT_CITATIONS}")
    return {"max_output_tokens": output, "count_reasoning_tokens": count, "reasoning_tokens": reasoning,
            "context_preflight": preflight, **({"structured_ballots": structured} if structured else {}),
            **({"fit_darwin_advice": True} if preflight and fit_darwin_advice else {}),
            **({"output_budget_fit": output_budget_fit} if output_budget_fit is not None else {}),
            **({"fit_model_output": True} if fit_model else {}),
            **({"line_citations": True} if lines else {}),
            **({"constrain_line_citations": True} if structured and lines and constrain else {}),
            **({"strict_numbered_ballots": True} if structured and lines and strict_numbered_ballots else {}),
            **({"constrain_finding_lines": True} if structured and constrain_finding_lines else {}),
            **({"constrain_question_quotes": True} if structured and constrain_question_quotes else {}),
            **({"verified_reply_max_bytes": verified_reply_max_bytes} if verified_reply_max_bytes else {}),
            **({"stop_on_transport_failure": True} if stop_on_transport_failure else {}),
            **({"stop_after_stable_rounds": stable_rounds} if stable_rounds else {}),
            **({"hold_read_timeouts": True} if hold_read_timeouts else {}),
            **({"enforce_output_budget": enforce_output_budget} if enforce_output_budget is not None else {}),
            **({"require_quote_citation_array": True} if structured and not lines and quote_array else {}),
            **({"correct_citation_entries": True} if not lines and correct_entries else {}),
            **({"reserve_output_context": True} if preflight and reserve else {}),
            **({"tokenizer_seat_time_fraction": tokenizer_seat_time_fraction}
               if preflight and tokenizer_seat_time_fraction is not None else {}),
            **({"refit_output_on_context_refusal": True} if preflight and reserve and refit else {}),
            **({"prior_ballot_field_bytes": prior_bytes} if prior_bytes else {}),
            **sharing,
            **({"include_prior_ballot_tally": True} if tally else {}),
            **({"include_prior_citation_feedback": True} if feedback else {}),
            **({"citation_feedback_version": citation_feedback_version} if citation_feedback_version else {}),
            **({"include_prior_output_feedback": True} if output_feedback else {}),
            **({"output_feedback_version": output_feedback_version} if output_feedback_version else {}),
            **({"ballot_field_chars": ballot_field_chars} if ballot_field_chars else {}),
            **({"ballot_max_citations": ballot_max_citations} if ballot_max_citations else {}),
            **({"deduplicate_citations": True} if deduplicate else {})}


def _ballot_provider(llm, seat):
    get_provider = getattr(llm, "get_provider", None)
    if not (seat.pool_name or seat.openrouter_quote) and callable(get_provider):
        return get_provider(seat.instance or seat.provider)
    return None


def _native_ballot_supported(provider, seat):
    supports = getattr(provider, "supports_chat_response_schema", None)
    return callable(supports) and supports(seat.model) is True


def _structured_ballot_for(policy, name):
    mode = (policy or {}).get("structured_ballots")
    return mode is True or (isinstance(mode, list) and name in mode)


def _admit_ballot_routes(llm, seats, policy, *, settled=()):
    if (policy or {}).get("fit_darwin_advice") and not any(
        seat.engine == "darwin" and not seat.openrouter_quote for seat in seats
    ):
        policy = {key: value for key, value in policy.items() if key != "fit_darwin_advice"}
    mode = (policy or {}).get("structured_ballots")
    if not mode:
        return policy
    if mode == "auto":
        names = sorted(seat.name for seat in seats if seat.name not in settled and (
            (seat.openrouter_quote or {}).get("structured_outputs") is True
            or _native_ballot_supported(_ballot_provider(llm, seat), seat)
        ))
        if names:
            return {**policy, "structured_ballots": names}
        schema_options = {
            "structured_ballots", "constrain_line_citations", "strict_numbered_ballots", "constrain_finding_lines",
            "constrain_question_quotes", "require_quote_citation_array",
        }
        return {key: value for key, value in policy.items() if key not in schema_options}
    if isinstance(mode, list) and not set(mode) <= {seat.name for seat in seats}:
        raise ValueError("Structured ballot policy names a seat outside the roster")
    for seat in seats:
        if seat.name in settled or not _structured_ballot_for(policy, seat.name):
            continue
        if seat.openrouter_quote:
            if seat.openrouter_quote.get("structured_outputs") is not True:
                raise ValueError(f"Seat {seat.name!r} needs a pinned OpenRouter endpoint that advertises structured outputs")
            continue
        if seat.pool_name:
            raise ValueError(f"Seat {seat.name!r} needs a single pinned route for structured ballots")
        provider = _ballot_provider(llm, seat)
        if isinstance(mode, list):
            if not _native_ballot_supported(provider, seat):
                raise ValueError(f"Seat {seat.name!r} does not advertise native JSON Schema for structured ballots")
        else:
            parameters = getattr(provider, "get_supported_parameters", None)
            if not callable(parameters) or "response_format" not in parameters(seat.model):
                raise ValueError(f"Seat {seat.name!r} does not advertise response_format for structured ballots")
    return policy


def _seat_generation(llm, seat, output_limit, policy, workspace_limit=None):
    generation = {"max_output_tokens": output_limit, "reasoning": "shared"}
    if not policy or policy["count_reasoning_tokens"] or seat.pool_name or seat.openrouter_quote:
        return generation
    get_provider = getattr(llm, "get_provider", None)
    if not callable(get_provider):
        return generation
    provider = get_provider(seat.instance or seat.provider)
    parameters = getattr(provider, "get_supported_parameters", None)
    if not callable(parameters) or "thinking_token_budget" not in parameters(seat.model):
        return generation
    answer = min(output_limit, workspace_limit) if workspace_limit is not None else output_limit
    reasoning = policy["reasoning_tokens"]
    if workspace_limit is not None:
        reasoning = min(reasoning, workspace_limit - answer)
    return {"max_output_tokens": answer + reasoning, "reasoning": "separate", "reasoning_tokens": reasoning,
            "answer_token_allowance": answer}


def _council_cards(llm, seat):
    if hasattr(llm, "get_chat_model_card"):
        instance = llm.get_provider(seat.instance or seat.provider)
        card = llm.get_chat_model_card(instance, seat.model)
        tariff = getattr(llm, "get_chat_tariff_card", None)
        return card, tariff(instance, seat.model) if tariff else card
    get_card = getattr(llm, "get_model_card", None)
    card = get_card(seat.adapter, seat.model) if get_card else None
    return card, card


def _fit_generation(generation, limit, output_budget_fit):
    total = min(limit, generation["max_output_tokens"])
    if generation["reasoning"] == "separate":
        if output_budget_fit == "answer_first":
            reasoning = total - min(total, generation["answer_token_allowance"])
        else:
            reasoning = generation["reasoning_tokens"] * total // generation["max_output_tokens"]
        generation = {**generation, "reasoning_tokens": reasoning, "answer_token_allowance": total - reasoning}
    return {**generation, "max_output_tokens": total}


def _fit_model_generation(generation, card, policy):
    if (policy or {}).get("fit_model_output"):
        cap = getattr(getattr(card, "context", None), "max_output_tokens", None)
        if type(cap) is int and 0 < cap < generation["max_output_tokens"]:
            return {**_fit_generation(generation, cap, policy.get("output_budget_fit")), "model_output_limit": cap}
    return generation


def _request_generation(llm, seat, output_limit, policy, guard):
    generation = _seat_generation(llm, seat, output_limit, policy, guard.output_limit if guard is not None else None)
    if (policy or {}).get("fit_model_output") and not seat.pool:
        card, tariff = _council_cards(llm, seat)
        generation = _fit_model_generation(generation, tariff if guard is not None else card, policy)
    return generation


async def _size_seat_generation(llm, seat, brief, system, generation, *, response_format=None, reserve_output=False,
                                output_budget_fit=None, tokenizer_deadline=None):
    """Check the independently prepared brief and fit native generation to the remaining window."""
    from llmcore.exceptions import ContextLengthError, ProviderError, RequiredContextOverflow
    from llmcore.models import Message, Role

    preview = getattr(llm, "preview_context_for_chat", None)
    if seat.pool_name or not callable(preview):
        return generation, None, None
    preview_parameters = inspect.signature(preview).parameters
    if "local_only" not in preview_parameters:
        return generation, None, None
    generation_parameters = inspect.signature(llm.chat_with_usage).parameters
    reserve_output = (reserve_output and "response_token_reserve" in preview_parameters
                      and "response_token_reserve" in generation_parameters)
    instance = seat.instance or seat.provider
    # Measure intact instructions with only the minimum generation space.
    # Use the same discoverable model window as dispatch, even on a cold route.
    preview_options = {"response_token_reserve": 1} if reserve_output else {}
    if "include_window_evidence" in preview_parameters:
        preview_options["include_window_evidence"] = True
    prepared_preview = partial(preview, brief, provider_name=instance, model_name=seat.model,
                               system_message=system, local_only=not reserve_output, enable_rag=False,
                               **preview_options)
    probe = getattr(llm, "measure_rendered_chat_window", None)
    can_bind_window = (
        reserve_output and callable(probe) and "rendered_context_window" in preview_parameters
        and "rendered_context_window" in generation_parameters
    )
    can_bind_input = can_bind_window and "response_format" in preview_parameters

    tokenizer_preflight = None

    async def measure_before_cutoff(count, *args, **kwargs):
        nonlocal tokenizer_preflight
        if tokenizer_deadline is not None and asyncio.get_running_loop().time() >= tokenizer_deadline:
            tokenizer_preflight = "skipped_by_seat_budget"
            return None
        timeout = asyncio.timeout_at(tokenizer_deadline)
        try:
            async with timeout:
                return await count(*args, **kwargs)
        except TimeoutError:
            if not timeout.expired():
                raise
            tokenizer_preflight = "seat_budget_expired"
            return None
        except ProviderError:
            return None

    async def measured_window(messages, *, near_limit):
        return await measure_before_cutoff(
            probe, messages, provider_name=instance, model_name=seat.model, response_format=response_format,
            reasoning_effort=seat.effort, near_limit=near_limit,
        )

    rendered_window = None
    rejected_window = None
    fallback_window = None
    try:
        prepared = await prepared_preview()
    except RequiredContextOverflow as exc:
        selection = getattr(exc, "context_window_evidence", None)
        if not can_bind_window or selection is None:
            raise
        soft_window = selection.source in {"default_fallback", "configured_fallback", "model_card", "provider_cache"}
        if not soft_window and not can_bind_input:
            raise
        required = [Message(role=Role.SYSTEM, content=system)] if system else []
        required.append(Message(role=Role.USER, content=brief))
        rendered_window = await measured_window(required, near_limit=True)
        if rendered_window is None:
            raise
        exact_window = rendered_window.for_exact_input() if can_bind_input else None
        if exact_window is None and (not soft_window or rendered_window.measurement.context_window <= exc.limit):
            raise
        rendered_window = exact_window or rendered_window
        rejected_window = selection.to_record()
        if soft_window:
            fallback_window = rejected_window
        try:
            prepared = await prepared_preview(
                rendered_context_window=rendered_window,
                **({"response_format": response_format} if exact_window is not None else {}),
            )
        except RequiredContextOverflow as measured_error:
            if measured_error.context_window_evidence is not None:
                measured_error.context_window_evidence = replace(
                    measured_error.context_window_evidence, discovery=selection.discovery,
                )
            raise
    messages = [Message.model_validate(row) for row in prepared["prepared_messages"]]
    if ((system and not any(m.role == Role.SYSTEM and m.content == system for m in messages))
            or not any(m.role == Role.USER and m.content == brief for m in messages)):
        raise ContextLengthError(seat.model, message="Council preparation altered required instructions or evidence.")
    local_evidence = {"basis": "local_estimate", "input_tokens": prepared["final_token_count"],
                      "context_window": prepared["max_tokens_for_model"]}
    if selection := prepared.get("context_window_evidence"):
        local_evidence["window_evidence"] = selection
    evidence = local_evidence
    margin = prepared.get("safety_margin_tokens") or 0
    local_remaining = evidence["context_window"] - evidence["input_tokens"] - margin
    get_provider = getattr(llm, "get_provider", None)
    provider = get_provider(instance) if callable(get_provider) else None
    measure = getattr(provider, "count_rendered_chat_tokens", None)
    destination_revision = getattr(provider, "chat_destination_revision", None)
    exact = None
    if rendered_window is not None:
        if [(m.role, m.content) for m in messages] != [(m.role, m.content) for m in required]:
            raise ContextLengthError(seat.model, message="Council preparation changed the measured tokenizer input.")
        exact = rendered_window.measurement
    elif can_bind_input and callable(measure) and callable(destination_revision) and destination_revision():
        bound = await measured_window(messages, near_limit=generation["max_output_tokens"] >= local_remaining)
        if bound is not None:
            exact = bound.measurement
            rendered_window = bound.for_exact_input()
    elif callable(measure):
        params = inspect.signature(measure).parameters
        supports_format = "response_format" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        options = {"response_format": response_format} if response_format is not None else {}
        if not options or supports_format:
            if "near_limit" in params and reserve_output:
                options["near_limit"] = generation["max_output_tokens"] >= local_remaining
            exact = await measure_before_cutoff(measure, messages, seat.model, reasoning_effort=seat.effort, **options)
    if exact is not None:
        discovery = (rejected_window or selection or {}).get("discovery", "not_requested")
        evidence = {"basis": "provider_tokenizer", "input_tokens": exact.input_tokens,
                    "context_window": exact.context_window, "window_evidence": {
                        "tokens": exact.context_window, "source": "provider_tokenizer", "discovery": discovery,
                    }}
        if fallback_window is not None:
            evidence["fallback_window"] = fallback_window
    window = evidence["context_window"]
    input_tokens = evidence["input_tokens"]
    remaining = window - input_tokens - margin
    limiting = evidence
    measured_input = rendered_window is not None and getattr(rendered_window, "uses_measured_input", False)
    if reserve_output and not measured_input and local_remaining < remaining:
        # The request must also fit llmcore's mandatory-context packing.
        remaining = local_remaining
        limiting = local_evidence
    if remaining < 1:
        error = ContextLengthError(seat.model, limit=limiting["context_window"], actual=limiting["input_tokens"])
        error.council_window_evidence = limiting.get("window_evidence")
        raise error
    generation = _fit_generation(generation, remaining, output_budget_fit)
    if tokenizer_preflight is not None:
        evidence["tokenizer_preflight"] = tokenizer_preflight
    if reserve_output:
        evidence["response_token_reserve"] = generation["max_output_tokens"]
        if measured_input:
            evidence["packing_basis"] = "provider_tokenizer"
        if limiting is not evidence:
            evidence["packing_input"] = local_evidence | {"output_allowance": local_remaining}
    return generation, evidence, rendered_window


def _local_context_rejection(error):
    from llmcore.exceptions import RequiredContextOverflow

    if isinstance(error, RequiredContextOverflow):
        rejection = {"context_window": error.limit, "required_input_tokens": error.required_input,
                     "input_token_allowance": error.available_input}
    elif error.limit > 0 and error.actual > 0:
        rejection = {"context_window": error.limit, "reported_tokens": error.actual}
    else:
        return None
    window = getattr(error, "context_window_evidence", None)
    evidence = window.to_record() if window is not None else getattr(error, "council_window_evidence", None)
    if evidence and evidence["tokens"] == error.limit:
        rejection["window_evidence"] = evidence
    return rejection


def _seat_output_options(llm, seat, generation, context, rendered_window):
    options = {_output_cap_parameter(llm, seat): generation["max_output_tokens"]}
    if reserve := (context or {}).get("response_token_reserve"):
        options["response_token_reserve"] = reserve
        if rendered_window is not None:
            options["rendered_context_window"] = rendered_window
    if generation["reasoning"] == "separate":
        options["thinking_token_budget"] = generation["reasoning_tokens"]
    return options


async def prepare_managed_council(
    llm, seats, facilitator, budget_limit, *, requested_limit=None, structured_ballots=False,
):
    """Choose the roster's output limit and read configured endpoint tariffs."""
    get_provider = getattr(llm, "get_provider", None)
    if budget_limit is None:
        return seats, facilitator, requested_limit
    default_limit = min(requested_limit or _LEGACY_OUTPUT_TOKENS, budget_limit)
    if not callable(get_provider):
        return seats, facilitator, default_limit

    from llmcore.exceptions import ConfigError

    def quote_operation(seat):
        if seat is None or seat.pool_name:
            return None
        try:
            provider = get_provider(seat.provider)
        except ConfigError:
            return None  # The usual roster resolution reports unavailable routes.
        operation = getattr(provider, "prepare_managed_text_quote", None)
        return operation if callable(operation) else None

    participants = [(seat, quote_operation(seat)) for seat in [*seats, facilitator]]
    all_managed = bool(seats) and all(operation for seat, operation in participants if seat is not None)
    output_limit = budget_limit if all_managed and requested_limit is None else default_limit

    async def prepare(seat, operation):
        if operation is None:
            return seat
        parameters = inspect.signature(operation).parameters
        options = {}
        if seat.effort is not None:
            if "reasoning_effort" not in parameters:
                raise ValueError("This llmcore build cannot quote a managed OpenRouter reasoning effort")
            options["reasoning_effort"] = seat.effort
        wants_schema = structured_ballots is True or structured_ballots == "auto" or (
            isinstance(structured_ballots, list) and seat.name in structured_ballots
        )
        if wants_schema and seat is not facilitator and "advertise_structured_outputs" in parameters:
            options["advertise_structured_outputs"] = True
        quote = await operation(seat.model, output_limit, **options)
        return replace(seat, openrouter_quote=quote.record())

    quotes = await asyncio.gather(*(prepare(seat, operation) for seat, operation in participants))
    return quotes[:-1], quotes[-1], output_limit


def parse_seats(specs: list[str], *, minimum: int = 2, settings=None) -> list[Seat]:
    seats = [Seat.from_spec(spec, settings=settings) for spec in specs]
    if len(seats) < minimum or len({s.name for s in seats}) != len(seats):
        if minimum == 1:
            raise ValueError("Choose at least one uniquely named seat.")
        raise ValueError("Choose at least two uniquely named seats.")
    return seats


class CouncilRosterChanged(ValueError):
    """Admission failed before dispatch because the inspected roster is no longer available."""


class CouncilChargeChanged(ValueError):
    """A winning pool charge could not be verified at publication."""


TEXT_COUNCIL_TYPES = frozenset({"chat", "completion", "code", "multimodal"})


async def council_effort_catalogs(llm, seats, facilitator=None) -> dict:
    """Verify exact live-only choices once for a preview or a dispatch admission."""
    participants = [*seats, facilitator] if facilitator is not None else seats
    explicit = [seat for seat in participants if seat.effort is not None and not seat.openrouter_quote]
    if not explicit:
        return {}
    from wairu.repl.model_catalog import native_openrouter_efforts
    from wairu.repl.route_picker import _adapter, model_effort_choices

    available = llm.get_available_providers()
    routes = {
        (seat.provider, seat.model) for seat in explicit
        if seat.provider in available and _adapter(llm.get_provider(seat.provider)) == "openrouter"
        and (seat.listed_effort or seat.effort not in model_effort_choices(llm, seat.provider, seat.model))
    }
    return await native_openrouter_efforts(llm, routes)


def council_order(value: str, facilitator: Seat | None, rounds: int) -> str:
    if type(rounds) is not int or not 1 <= rounds <= MAX_COUNCIL_ROUNDS:
        raise ValueError(f"Choose 1 to {MAX_COUNCIL_ROUNDS} council rounds")
    if value not in ("concurrent", "fixed", "facilitator"):
        raise ValueError("Choose concurrent, fixed or facilitator council order")
    if value == "facilitator" and (facilitator is None or rounds < 2):
        raise ValueError("Facilitator voting order requires a facilitator and at least two rounds")
    return value


def council_knowledge(value: str, order: str) -> str:
    if value not in ("previous-round", "latest"):
        raise ValueError("Choose previous-round or latest council knowledge")
    if value == "latest" and order == "concurrent":
        raise ValueError("Latest council knowledge requires fixed voting order or facilitator order")
    return value


def _require_engine_admission(seats, facilitator, budget_id):
    if facilitator and facilitator.engine != "lite":
        raise ValueError("The Council facilitator uses the Lite engine. Select Darwin on a voting seat.")
    if any(seat.engine == "darwin" for seat in seats) and not budget_id:
        raise ValueError("Darwin Council seats require a workspace budget and a recorded run")


def council_roster(
    llm: Any, seats: list[Seat] | tuple[Seat, ...], facilitator: Seat | None,
    rounds: int, budget_id: str | None, output_limit: int | None, *, roles: dict | None = None,
    guarded_stream: bool = False, bind_destinations: bool | None = False, order: str = "concurrent",
    knowledge: str = "previous-round", evidence_requests: bool = False, decision_method: str | None = None,
    decision_prompts_sha256: str | None = None, quorum: dict | None = None, live_efforts: dict | None = None,
    require_citations: bool = False, generation_policy: dict | None = None, workspace_output_limit: int | None = None,
    max_parallel: int = LEGACY_COUNCIL_PARALLEL, required_rationale: dict | None = None, carried_seats=(),
    retained_rows: dict | None = None,
) -> tuple[list[Seat], Seat | None, dict]:
    """Preview exact configured routes and local card prices without submitting requests."""
    from llmcore.routing.reservations import SpendError, SpendQuote

    _require_engine_admission(seats, facilitator, budget_id)
    ordered = council_order(order, facilitator, rounds) != "concurrent"
    latest = council_knowledge(knowledge, order) == "latest"
    retained_rows = retained_rows or {}
    settled = {name for role, name in retained_rows if role == "voter"}

    def pin(seat: Seat) -> Seat:
        return seat.pin(
            llm, output_limit if budget_id else None, guarded_stream=guarded_stream,
            bind_destinations=True if seat.destination_bindings() else bind_destinations,
            live_efforts=live_efforts,
            retain_direct_phases=bool(budget_id and (generation_policy or {}).get("verified_reply_max_bytes")),
        )

    pinned = [seat if seat.name in carried_seats or seat.name in settled else pin(seat) for seat in seats]
    moderator = facilitator
    if facilitator and ("facilitator", facilitator.name) not in retained_rows:
        moderator = pin(facilitator)
    generation_policy = _admit_ballot_routes(
        llm, [seat for seat in pinned if seat.name not in carried_seats], generation_policy, settled=settled,
    )
    if decision_method == "paired" and len({seat.model_identity() for seat in pinned}) != 2:
        raise ValueError("Paired synthesis needs two distinct configured model identities")
    participants = [(seat, method_calls(decision_method, index, rounds), "voter") for index, seat in enumerate(pinned)]
    if moderator:
        participants.append((moderator, rounds - 1, "facilitator"))
    rows = []
    pooled = any(seat.pool for seat, _, _ in participants)
    managed = any(seat.openrouter_quote for seat, _, _ in participants)
    transport = (MANAGED_OPENROUTER_STREAM_TRANSPORT if managed else
                 POOLED_STREAM_TRANSPORT if pooled else SCHEDULED_STREAM_TRANSPORT)
    voting_candidates = {}
    voting_routes = set()
    for seat in pinned:
        if seat.pool and seat.name not in carried_seats:
            for offer in seat.pool.offers:
                key = (offer["provider"], offer["model"])
                voting_candidates.setdefault(key, []).append(seat.name)
                voting_routes.add((offer["instance"], offer["model"]))
        else:
            voting_candidates.setdefault(seat.model_identity(), []).append(seat.name)
            voting_routes.add((seat.instance, seat.model))
    for seat, count, role in participants:
        if (row := retained_rows.get((role, seat.name))) is not None:
            if any(row.get(key) != value for key, value in seat.record().items()):
                raise ValueError("The saved roster row differs from the settled Council route")
            rows.append(row)
            continue
        if seat.name in carried_seats:
            rows.append({**seat.record(), "role": role, "calls": 0, "attempt_ceiling_nusd": 0, "carried": True})
            continue
        generation = _seat_generation(llm, seat, output_limit or _LEGACY_OUTPUT_TOKENS,
                                      generation_policy, workspace_output_limit)
        if seat.pool:
            quotes = [SpendQuote(**offer["quote"]) for offer in seat.pool.offers]
            rows.append({
                **seat.record(), "role": role, "calls": count,
                "attempt_ceiling_nusd": max(quote.ceiling_nusd for quote in quotes),
                "all_candidates_ceiling_nusd": sum(quote.ceiling_nusd for quote in quotes),
                **({"generation": generation} if generation_policy else {}),
                "candidates": [
                    {**offer, "attempt_ceiling_nusd": quote.ceiling_nusd}
                    for offer, quote in zip(seat.pool.offers, quotes, strict=True)
                ],
            })
            continue
        card, pricing_card = _council_cards(llm, seat)
        if card and card.model_type not in TEXT_COUNCIL_TYPES:
            raise ValueError(f"{seat.target} has a {card.model_type} card and cannot join a text council")
        if seat.openrouter_quote:
            from llmcore.providers.openrouter_spending import OpenRouterTextQuote

            quote = OpenRouterTextQuote.from_record(seat.openrouter_quote)
        else:
            generation = _fit_model_generation(generation, pricing_card if budget_id else card, generation_policy)
            try:
                quote = SpendQuote.from_card(
                    pricing_card.provider if pricing_card else seat.adapter,
                    seat.model, pricing_card, generation["max_output_tokens"],
                )
            except SpendError:
                quote = None
        rows.append({
            **seat.record(),
            "role": role,
            "calls": count * seat.model_calls,
            **({"ballots": count} if seat.engine == "darwin" else {}),
            "attempt_ceiling_nusd": quote.ceiling_nusd if quote else None,
            "tariff_sha256": quote.price_revision if quote else None,
            "tariff_provider": quote.provider if quote else None,
            **({"generation": generation} if generation_policy else {}),
        })
    projection = {
        "schema": "wairu.council.roster.v1",
        **({"decision_method": decision_method, "decision_prompts_sha256": decision_prompts_sha256}
           if decision_method else {}),
        **({"evidence_requests": REQUEST_PROTOCOL} if evidence_requests else {}),
        **({"citation_policy": REQUIRED_RATIONALE_POLICY, "required_rationale": required_rationale}
           if required_rationale else {"citation_policy": RATIONALE_CITATION_POLICY} if require_citations else {}),
        **({"order": order} if ordered else {}),
        **({"max_parallel": max_parallel} if max_parallel != LEGACY_COUNCIL_PARALLEL else {}),
        **({"knowledge": knowledge} if latest else {}),
        **({"transport": transport} if guarded_stream else {}),
        **({"voter_roles": roles} if roles else {}),
        **({"quorum": council_quorum(quorum, [s.name for s in seats])} if quorum is not None else {}),
        "seats": rows,
        "rounds": rounds,
        "budget_id": budget_id,
        "output_token_limit": output_limit or _LEGACY_OUTPUT_TOKENS,
        **({"generation_policy": generation_policy} if generation_policy else {}),
        "voting_seats": len(pinned),
        "distinct_voting_routes": len(voting_routes),
        "distinct_adapter_models": len(voting_candidates),
        "max_model_calls": sum(row["calls"] for row in rows),
        "one_attempt_total_nusd": (
            sum(row["calls"] * row["attempt_ceiling_nusd"] for row in rows)
            if all(row["attempt_ceiling_nusd"] is not None for row in rows) else None
        ),
    }
    if pooled:
        projection["overlapping_voters"] = [
            {"adapter": adapter, "model": model, "seats": list(dict.fromkeys(names))}
            for (adapter, model), names in voting_candidates.items() if len(set(names)) > 1
        ]
        projection["all_candidates_total_nusd"] = (
            sum(row["calls"] * row.get("all_candidates_ceiling_nusd", row["attempt_ceiling_nusd"]) for row in rows)
            if projection["one_attempt_total_nusd"] is not None else None
        )
    return pinned, moderator, {**projection, "sha256": contract_digest(projection)}


def reviewed_council_roster(
    llm, seats, facilitator, rounds, budget_id, output_limit, *, bind_destinations=None, expected=None, **options,
):
    """Pin reviewed requests when the client can enforce the destination."""
    assemble = partial(council_roster, llm, seats, facilitator, rounds, budget_id, output_limit, **options)
    if bind_destinations is not None:
        return assemble(bind_destinations=bind_destinations)
    chat = getattr(llm, "chat_with_usage", None)
    if (
        not callable(getattr(llm, "preview_chat_destination", None))
        or not callable(chat) or "expected_destinations" not in inspect.signature(chat).parameters
    ):
        return assemble()
    # A digest from an older preview remains valid under its original contract.
    if expected is not None:
        legacy = assemble()
        if legacy[2]["sha256"] == expected:
            return legacy
    return assemble(bind_destinations=True if budget_id is not None else None)


def _read_object(text: str) -> dict:
    if not isinstance(text, str):
        raise ValueError("Expected response text")
    text = text.strip()
    if fenced := re.fullmatch(r"```json[ \t]*\r?\n(.*)\r?\n```", text, flags=re.IGNORECASE | re.DOTALL):
        text = fenced[1]

    def fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate response fields")
        return result

    obj = json.loads(text, object_pairs_hook=fields)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


_BALLOT_EXPLANATIONS = ("rationale", "strongest_objection", "verification")


def _ballot(
    text: str, options: list[str], *, with_sources: bool = False,
    with_requests: bool = False, can_assess: bool = False,
) -> dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError("Expected ballot text")
    ballot = _read_object(text)
    if not with_sources and ballot.get("citations") == []:
        # Some models emit an empty optional field even when they received no source passages.
        ballot.pop("citations")
    required = _BALLOT_EXPLANATIONS
    fields = set(ballot) - ({"citations"} if with_sources else set())
    if with_requests:
        fields.discard("evidence_requests")
    if can_assess:
        fields.discard("evidence_assessment")
    if fields != {"choice", *required}:
        raise ValueError("invalid ballot fields")
    if ballot["choice"] is not None and ballot["choice"] not in options:
        raise ValueError("choice outside the supplied options")
    if any(not isinstance(ballot[k], str) or not ballot[k].strip() for k in required):
        raise ValueError("missing ballot explanation")
    for field in required:
        ballot[field].encode("utf-8")
    return ballot


def _ballot_response_format(options, source_ids, *, with_requests, can_assess, line_citations=False,
                            require_citations=False, line_entries=None, require_quote_citation_array=False,
                            ballot_field_chars=0, ballot_max_citations=0, strict_numbered_ballots=False):
    string = {"type": "string"}

    def object_schema(properties, required):
        return {"type": "object", "properties": properties, "required": list(required),
                "additionalProperties": False}

    explanation = {**string, "maxLength": ballot_field_chars} if ballot_field_chars else string
    properties = dict.fromkeys(_BALLOT_EXPLANATIONS, explanation)
    if source_ids:
        citation_fields = {
            "field": {"type": "string", "enum": list(_BALLOT_EXPLANATIONS)},
            "entry_id": {"type": "string", "enum": list(source_ids)},
        }
        if line_citations:
            citation_fields["line"] = {"type": "integer", "minimum": 1}
        else:
            citation_fields.update(quote=string, offset={"type": "integer", "minimum": 0})
        citation = object_schema(citation_fields, ("field", "entry_id", "line" if line_citations else "quote"))
        properties["citations"] = {"type": "array", "items": citation, "maxItems": ballot_max_citations or MAX_BALLOT_CITATIONS}
        if line_citations and line_entries is not None:
            choices = [
                object_schema({**citation_fields, **fields}, citation["required"])
                for fields in citation_line_fields({key: line_entries[key] for key in source_ids})
            ]
            if choices:
                properties["citations"]["items"] = choices[0] if len(choices) == 1 else {"anyOf": choices}
            else:
                properties["citations"]["maxItems"] = 0
    if with_requests:
        request = object_schema({
            "kind": {"type": "string", "enum": ["source", "verification"]},
            "need": string, "why": string,
        }, ("kind", "need", "why"))
        properties["evidence_requests"] = {"type": "array", "items": request, "maxItems": 4}
    if can_assess:
        properties["evidence_assessment"] = {"type": "string", "enum": list(ASSESSMENTS)}
    # Backends that preserve schema order let the voter explain the evidence
    # before choosing an outcome.
    properties["choice"] = {"type": ["string", "null"], "enum": [*options, None]}
    required = [*_BALLOT_EXPLANATIONS, "choice"]
    if require_citations and source_ids and (line_citations or require_quote_citation_array):
        # An abstention can still provide an empty array.
        required.insert(-1, "citations")
    # Strict schemas need every property to be required. Numbered citations
    # have no optional offset field, and evidence requests remain optional.
    strict = len(properties) == len(_BALLOT_EXPLANATIONS) + 1 or (
        strict_numbered_ballots and line_citations and set(properties) == set(required)
    )
    return {"type": "json_schema", "json_schema": {
        "name": "wairu_council_ballot_v1",
        "strict": strict,
        "schema": object_schema(properties, required),
    }}


def _output_cap_parameter(llm, seat: Seat) -> str:
    """Use the direct model's declared output cap spelling."""
    from wairu.sessions.context_window import declared_output_token_parameter

    get_provider = getattr(llm, "get_provider", None)
    if seat.pool or not callable(get_provider):
        return "max_tokens"
    instance = get_provider(seat.instance or seat.provider)
    return declared_output_token_parameter(instance, seat.model) or "max_tokens"


def _check_direct_destination(llm: Any, target: str, revision: str) -> None:
    from llmcore.exceptions import ConfigError
    from llmcore.routing.reservations import DestinationChanged

    try:
        current = checked_destination(llm, target)
    except (ConfigError, ValueError) as exc:
        raise DestinationChanged() from exc
    if current != revision:
        raise DestinationChanged()


def _supports_read_timeout_retry(llm: Any, seat: Seat) -> bool:
    return (
        getattr(llm, "supports_single_attempt_chat_read_timeout", False) is True
        and bool(seat.destination_bindings())
        and seat.effort is None
        and getattr(llm.get_provider(seat.instance), "supports_chat_read_timeout", False) is True
    )


def _record_provider_failure(record, error, *, observed_failure, timeout_scope=None):
    summary = record.get("provider_diagnostics", {"observed_routes": 0, "routes": []})
    if timeout_scope is not None:
        failure = {"kind": "transport_timeout", "timeout_scope": timeout_scope}
    else:
        last = summary["routes"][-1] if summary["routes"] else {}
        failure = provider_failure_metadata(
            error, observed_status=last.get("status_code") if last.get("outcome") == "failed" else None,
            observed_failure=observed_failure,
        )
    if failure is not None:
        record["provider_diagnostics"] = {**summary, "failure": failure}


async def _ask_managed_text_request(llm, seat, guard, started_at, request, observe):
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending

    from wairu.sessions.openrouter_recovery import read_managed_text_reply

    with openrouter_accounting_scope(guard, partial(observe, source="dispatch") if observe else None, defer=True):
        try:
            return await request()
        except OpenRouterAccountingPending as exc:
            if not guard.openrouter_completion_staged:
                raise
            if exc.provider_error is not None and exc.provider_error.status_code not in {404, 429}:
                return {"status": "accounting_pending"}
            initial_pending = exc

    try:
        provider = llm.get_provider(seat.instance)
        reply = await read_managed_text_reply(
            guard.ledger, guard.budget, guard.owner, started_at, seat.target, seat.record(),
            provider=provider, wait_seconds=guard.accounting_wait_seconds, initial_pending=initial_pending,
            lookup_observer=partial(observe, source="recovery") if observe else None,
        )
    except (ValueError, OSError, sqlite3.Error):
        return {"status": "accounting_pending"}
    return reply or {"status": "accounting_pending"}


async def _ask(
    llm: Any,
    seat: Seat,
    brief: str,
    system: str,
    seat_seconds: int,
    guard: BudgetGuard | None = None,
    *,
    output_limit: int = _LEGACY_OUTPUT_TOKENS,
    generation_policy: dict | None = None,
    trace: TraceRecorder | None = None,
    trace_scope: dict | None = None,
    trace_inputs: dict | None = None,
    trace_memory_count: int | None = None,
    guarded_stream: bool = False,
    schedule: MemberSchedule | None = None,
    provider_capture=None,
    started_at: int | None = None,
    response_format: dict | None = None,
    http_read_timeout: int | None = None,
    stored_text: CouncilOpenAIResponse | None = None,
) -> dict:
    from llmcore.exceptions import ContextLengthError, RequiredContextOverflow, StreamCompletionUnconfirmed

    record = {"requested": seat.target, "resolved": None, "usage": None}
    deadline = asyncio.timeout(seat_seconds)
    if guarded_stream or seat.openrouter_quote or getattr(guard, "verified_text_reply_limit", 0):
        record["budget_owner"] = guard.owner
    if seat.pool:
        try:
            seat.pool.require_current(llm, output_limit)
        except ValueError as exc:
            return {**record, "status": "pool_changed", "error": str(exc)}
    destinations = seat.destination_bindings()
    observed_usage = CouncilUsageObservation()
    waits_before = getattr(guard, "reservation_waits", 0)
    wait_seconds_before = getattr(guard, "reservation_wait_seconds", 0.0)
    try:
        chat = llm.chat_with_usage
        observation = trace.provider_options(
            chat, council_inputs=(trace_inputs, system, brief) if trace_inputs is not None else None,
            **({"council_memory_count": trace_memory_count} if trace_memory_count is not None else {}),
            **(trace_scope or {}),
        ) if trace else {}
        async with deadline, provider_capture or nullcontext() as diagnostics:
            if diagnostics is not None:
                observation = observe_provider_options(chat, observation, diagnostics)
            observation = observed_usage.options(chat, observation)
            if destinations and guard is None:
                # llmcore's dispatch binding requires a spending guard.
                for target, revision in destinations.items():
                    _check_direct_destination(llm, target, revision)
            prepare = None
            if seat.openrouter_quote:
                from llmcore.providers.openrouter_spending import OpenRouterTextQuote

                output_options = {"openrouter_quote": OpenRouterTextQuote.from_record(seat.openrouter_quote)}
            else:
                context = rendered_window = None
                generation = _request_generation(llm, seat, output_limit, generation_policy, guard)
                if generation_policy and generation_policy["context_preflight"]:
                    fraction = generation_policy.get("tokenizer_seat_time_fraction")
                    tokenizer_deadline = None if fraction is None else deadline.when() - seat_seconds * (1 - fraction)
                    prepare = partial(
                        _size_seat_generation, llm, seat, brief, system, generation,
                        response_format=response_format,
                        reserve_output=guard is None and generation_policy.get("reserve_output_context", False),
                        output_budget_fit=generation_policy.get("output_budget_fit"),
                        tokenizer_deadline=tokenizer_deadline,
                    )
                    try:
                        generation, context, rendered_window = await prepare()
                    except ContextLengthError as exc:
                        if rejection := _local_context_rejection(exc):
                            record["context_rejection"] = rejection
                        raise
                    if context is not None:
                        record["request_context"] = context
                if generation_policy:
                    record["generation"] = generation
                output_options = _seat_output_options(llm, seat, generation, context, rendered_window)
            submit = partial(
                chat,
                brief,
                system_message=system,
                **seat.request_options(),
                save_session=False,
                enable_rag=False,
                tools=None,
                **({"response_format": response_format} if response_format is not None else {}),
                **({"spend_guard": guard} if guard else {}),
                **({"stream": True} if guarded_stream else {}),
                **({"request_schedule": schedule} if schedule else {}),
                **({"expected_destinations": destinations} if destinations and guard is not None else {}),
                **({"http_read_timeout": http_read_timeout} if http_read_timeout is not None else {}),
                **(stored_text.options(record) if stored_text else {}),
                **observation,
            )
            request = partial(submit, **output_options)
            if (seat.openrouter_quote and type(started_at) is int
                    and getattr(llm, "supports_deferred_openrouter_text_accounting", False) is True):
                observe = (partial(trace.accounting_lookup, step=trace_scope["round"] - 1, journal_seq=started_at)
                           if trace and trace_scope else None)
                request = partial(_ask_managed_text_request, llm, seat, guard, started_at, request, observe)
            try:
                answer = await request()
            except RequiredContextOverflow as exc:
                prior_reserve = output_options.get("response_token_reserve")
                if not (exc.request_not_sent is True and guard is None and prepare is not None and prior_reserve
                        and generation_policy.get("refit_output_on_context_refusal")):
                    raise
                try:
                    fitted, context, rendered_window = await prepare()
                except ContextLengthError as refit_error:
                    if rejection := _local_context_rejection(refit_error):
                        record["context_rejection"] = rejection
                    raise
                reserve = (context or {}).get("response_token_reserve")
                if reserve is None or reserve >= prior_reserve:
                    raise
                record["context_refit"] = {
                    **_local_context_rejection(exc), "previous_output_tokens": prior_reserve,
                    "refitted_output_tokens": reserve,
                }
                record.update(generation=fitted, request_context=context)
                for target, revision in destinations.items():
                    _check_direct_destination(llm, target, revision)
                answer = await submit(**_seat_output_options(llm, seat, fitted, context, rendered_window))
            finally:
                if isinstance(guard, BudgetGuard):
                    guard.retire_peer_reservations()
                if diagnostics is not None and (summary := diagnostics.summary()):
                    record["provider_diagnostics"] = summary
                if waits := getattr(guard, "reservation_waits", 0) - waits_before:
                    record.update(budget_waits=waits, budget_wait_ms=round(
                        (guard.reservation_wait_seconds - wait_seconds_before) * 1000,
                    ))
    except asyncio.TimeoutError as exc:
        scope = None
        if deadline.expired():
            scope = "route_queue" if schedule and schedule.ended_before_admission else "seat"
        _record_provider_failure(record, exc, observed_failure=True, timeout_scope=scope)
        if stored_text and stored_text.acceptance_observed:
            return {**record, "status": "reply_unconfirmed"}
        if getattr(guard, "verified_text_reply_staged", False) is True:
            return {**record, "status": "verified_reply_pending"}
        if getattr(guard, "openrouter_completion_staged", False):
            return {**record, "status": "accounting_pending"}
        if guard and await guard.has_unconfirmed():
            return {**record, "status": "budget_unconfirmed", "error": "Seat timed out before confirming spend"}
        return {**record, "status": "timed_out"}
    except Exception as exc:
        if isinstance(exc, RequiredContextOverflow) and exc.request_not_sent is True and "context_rejection" not in record:
            record["context_rejection"] = {**_local_context_rejection(exc), "stage": "preparation"}
        if stored_text and (stored_text.acceptance_observed or isinstance(exc, StreamCompletionUnconfirmed)):
            _record_provider_failure(record, exc, observed_failure=True)
            return {**record, "status": "reply_unconfirmed"}
        if getattr(guard, "verified_text_reply_staged", False) is True:
            return {**record, "status": "verified_reply_pending"}
        if getattr(guard, "openrouter_completion_staged", False):
            from llmcore.providers.openrouter_spending import OpenRouterAccountingPending

            if isinstance(exc, OpenRouterAccountingPending):
                return {**record, "status": "accounting_pending"}
        if destinations:
            from llmcore.routing.reservations import DestinationChanged

            if isinstance(exc, DestinationChanged):
                return {**record, "status": "destination_changed"}
        if guard and (status := guard.failure_status(exc)):
            _record_provider_failure(record, exc, observed_failure=False)
            if status == "budget_denied" and (denial := budget_denial(exc)):
                record["budget_denial"] = denial
            return {**record, "status": status, "error": str(exc)}
        if schedule is not None:
            from llmcore.routing.scheduling import RequestScheduleError

            if isinstance(exc, RequestScheduleError):
                if not exc.during_release and isinstance(exc.__cause__, ScheduleDeadline) and schedule.ended_before_admission:
                    _record_provider_failure(record, exc, observed_failure=False, timeout_scope="route_queue")
                status = "schedule_release_failed" if exc.during_release else "schedule_denied"
                return {**record, "status": status}
        if "context_rejection" not in record:
            _record_provider_failure(record, exc, observed_failure=True)
        if guard and await guard.has_unconfirmed():
            return {**record, "status": "budget_unconfirmed", "error_type": type(exc).__name__}
        return {**record, "status": "failed", "error_type": type(exc).__name__}

    if stored_text and stored_text.acceptance_observed:
        record["openai_response_accepted"] = True
    reply = await _completed_reply(llm, seat, record, answer, observed_usage, generation_policy, guard)
    if record.get("openai_response_accepted") and reply["status"] != "returned":
        return {**record, "status": "reply_unconfirmed"}
    return reply


async def _complete_recovered_openai(llm, seat, text, usage, evidence, generation_policy):
    record = {"requested": seat.target, "resolved": None, "usage": None, **evidence,
              "completion_recovered": True, "openai_response_accepted": True}
    return await _completed_reply(llm, seat, record, (text, usage), CouncilUsageObservation(), generation_policy, None)


async def _completed_reply(llm, seat, record, answer, observed_usage, generation_policy, guard):
    destinations = seat.destination_bindings()
    if isinstance(answer, dict):
        return {**record, **answer}
    text, usage = answer
    provider = getattr(usage, "adapter_provider", None) or usage.provider
    model = usage.model
    record["resolved"] = f"{provider}:{model}" if provider and model else None
    reported = getattr(usage, "reported_model", None)
    if isinstance(reported, str) and reported.strip():
        record["reported_model"] = reported
    record["usage"] = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        **observed_usage.counts(usage, provider, guarded=guard is not None),
    }
    if record.get("openai_response_accepted"):
        record["usage"].update({
            key: usage.provider_usage[key] for key in (
                "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "reasoning_tokens",
            ) if key in usage.provider_usage
        }, token_source="provider")
    if guard and record["usage"].get("token_source") == "provider":
        if attempt := observed_usage.spend_attempt(usage, provider):
            record["spend_attempt"] = attempt
    if (finish := getattr(usage, "finish_reason", None)) in ("stop", "length"):
        record["finish_reason"] = finish
    if record["resolved"] is None:
        return {**record, "status": "identity_unknown", **({} if seat.pool else {"response": text})}
    instance = getattr(usage, "configured_instance", None)
    if isinstance(instance, str) and instance:
        record["configured_instance"] = instance
    if destinations:
        target = f"{provider}:{model}#{instance}"
        expected = destinations.get(target)
        if not expected:
            return {**record, "status": "route_mismatch"}
        if guard is None:
            from llmcore.routing.reservations import DestinationChanged

            try:
                _check_direct_destination(llm, target, expected)
            except DestinationChanged:
                return {**record, "status": "destination_changed"}
            record["destination_verification"] = "configuration"
        elif getattr(usage, "destination_revision", None) != expected:
            return {**record, "status": "route_mismatch"}
        record["destination_revision"] = expected
    if seat.openrouter_quote:
        proof = getattr(usage, "openrouter_spend", None)
        billed = seat.openrouter_quote.get("canonical_model") or seat.model
        if (not proof or proof.get("billed_model", seat.model) != billed or reported not in (seat.model, billed)
                or (provider, model, instance) != (seat.adapter, seat.model, seat.instance)):
            return {**record, "status": "budget_unconfirmed"}
        record["openrouter_spend"] = proof
        record["usage"]["token_source"] = "provider"
    if seat.pool:
        try:
            charge = getattr(usage, "spend_attempt_id", None)
            if usage.pool != seat.pool.name or not isinstance(charge, str) or not charge or reported != model:
                raise ValueError("The pooled reply lacks a matching serving charge")
            quote = seat.pool.quote({"provider": provider, "instance": instance, "model": model})
            await guard.require_settled(
                attempt=charge, model=model, prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens, quote=quote,
            )
        except (AttributeError, ValueError, OSError, sqlite3.Error) as exc:
            return {**record, "status": "budget_unconfirmed", "error": str(exc)}
        record.update(
            response=text, status="returned",
            pool_spend={"attempt": charge, "price_revision": quote["price_revision"]},
        )
        return record
    record["response"] = text
    if seat.instance:
        matches = (provider, model, instance) == (seat.adapter, seat.model, seat.instance)
    else:
        matches = (record.get("configured_instance", provider), model) == (
            seat.provider,
            seat.model,
        )
    if not matches:
        return {**record, "status": "route_mismatch"}
    if (generation_policy or {}).get("enforce_output_budget"):
        generation = record.get("generation")
        overrun = (measured_output_overrun(record["usage"], generation) if guard or record.get("openai_response_accepted")
                   else observed_usage.output_overrun(usage, provider, generation))
        if overrun:
            record.update(completion_issue=OUTPUT_BUDGET_EXCEEDED, output_budget_overrun=overrun)
    return {**record, "status": "returned"}


def _completion_issue(record):
    if record.get("finish_reason") == "length":
        return {"completion_issue": "output_limit"}
    if isinstance(record["response"], str) and not record["response"].strip():
        return {"completion_issue": "empty_response"}
    return {}


def _previous_citation_feedback(record, packet, round_number, *, line_citations=False, version=None):
    if record.get("status") != "invalid_ballot":
        return None
    delivery = record.get("source_delivery") or {}
    if (delivery.get("status") != "returned" or delivery.get("packet_sha256") != packet["sha256"]
            or delivery.get("entries") != packet["seats"][record["seat"]]):
        return None
    issue = record.get("completion_issue")
    if issue == "invalid_citation":
        instruction = format_citation_rejection(record)
    elif issue == "citation_required" and version == 2:
        reference = ('Use the exact displayed integer in "line".' if line_citations else
                     'Copy literal source text into "quote". Include the relative byte "offset" for repeated text.')
        instruction = (
            'Include a verified rationale citation in the top-level "citations" array. '
            'Set "field" to "rationale" and copy the granted "entry_id". '
            f'{reference} Keep this array even if the rationale also mentions the source.'
        )
    elif issue == "citation_required":
        instruction = "Include a verified rationale citation from the supplied passages for a vote."
    elif issue == "citation_coverage_required":
        missing = record.get("missing_rationale_citations", ())
        if not missing or any(entry not in delivery["entries"] for entry in missing):
            return None
        instruction = "Add separate rationale citations for these required entries: " + ", ".join(missing) + "."
    else:
        return None
    if instruction:
        return {"round": round_number, "issue": issue, "instruction": instruction}
    return None


def _previous_output_feedback(record, round_number, *, version=None, ballot_field_chars=0, ballot_max_citations=0,
                              replacement=False):
    issue = record.get("completion_issue")
    if record.get("status") != "invalid_ballot":
        return None
    if issue in ("output_limit", OUTPUT_BUDGET_EXCEEDED):
        reason = ("Your previous ballot reached the generation limit." if issue == "output_limit" else
                  "The provider reported generation beyond your allotted token budget in the previous round.")
        if replacement:
            reason = ("The previous ballot for this seat reached the generation limit." if issue == "output_limit" else
                      "The provider reported generation beyond this seat's allotted token budget in the original Council.")
        instruction = (
            f"{reason} Start a new complete ballot in the required "
            "format. State your choice and keep each explanation to one short sentence. "
            "Include every required field and the minimum supporting citations or evidence requested."
        )
    elif version == 2 and issue == "ballot_length_limit" and ballot_field_chars:
        instruction = (
            f"A previous ballot explanation exceeded {ballot_field_chars} characters. "
            "Submit a new complete ballot. Rewrite rationale, strongest_objection and verification "
            "as short sentences, each within that limit. Include the required supporting evidence."
        )
    elif version == 2 and issue == "ballot_citation_limit" and ballot_max_citations:
        instruction = (
            f"Your previous ballot exceeded the source citation limit of {ballot_max_citations}. "
            "Submit a new complete ballot. Keep the required rationale citations, remove duplicates "
            "and use the remaining slots only for essential evidence."
        )
    else:
        return None
    return {"round": round_number, "issue": issue, "instruction": instruction}


def _vote(record: dict, options: list[str], entries: dict | None = None, *, with_requests=False, can_assess=False,
          require_citations=False, correct_citation_offsets=False, line_citations=False,
          deduplicate_citations=False, correct_citation_entries=False, ballot_field_chars=0, ballot_max_citations=0,
          required_rationale=()) -> dict:
    if record["status"] != "returned":
        return record
    if record.get("completion_issue") == OUTPUT_BUDGET_EXCEEDED:
        return {**record, "status": "invalid_ballot"}
    try:
        ballot = _ballot(record["response"], options, with_sources=entries is not None,
                         with_requests=with_requests, can_assess=can_assess)
        requests = parse_requests(ballot.pop("evidence_requests", []))
        if "evidence_assessment" in ballot and ballot["evidence_assessment"] not in ASSESSMENTS:
            raise ValueError("Invalid evidence assessment")
        assessment = ballot.pop("evidence_assessment", None)
    except (TypeError, ValueError, RecursionError):
        issue = _completion_issue(record) or {"completion_issue": "invalid_ballot_format"}
        return {**record, "status": "invalid_ballot", **issue}
    if ballot_field_chars and any(len(ballot[field]) > ballot_field_chars for field in _BALLOT_EXPLANATIONS):
        return {**record, "status": "invalid_ballot", "completion_issue": "ballot_length_limit"}
    if (ballot_max_citations and isinstance(citations := ballot.get("citations"), list)
            and len(citations) > ballot_max_citations):
        return {**record, "status": "invalid_ballot", "completion_issue": "ballot_citation_limit"}
    corrections = [] if correct_citation_offsets else None
    entry_corrections = [] if correct_citation_entries else None
    duplicates = [] if deduplicate_citations else None
    try:
        citations = (
            bind_citations(ballot.pop("citations", []), entries, offset_corrections=corrections,
                           entry_corrections=entry_corrections,
                           line_citations=line_citations, duplicate_citations=duplicates)
            if entries is not None else None
        )
    except (TypeError, ValueError, RecursionError) as exc:
        issue = _completion_issue(record)
        if (correct_citation_offsets or line_citations) and not issue:
            issue = {"completion_issue": "invalid_citation"}
            if isinstance(exc, CitationRejection):
                issue["citation_rejection"] = {"reason": exc.reason, "citation": exc.number}
        return {**record, "status": "invalid_ballot", **issue}
    if ballot["choice"] is not None:
        if required_rationale and (missing := missing_rationale_passages(required_rationale, citations or ())):
            return {**record, "status": "invalid_ballot", "completion_issue": "citation_coverage_required",
                    "missing_rationale_citations": missing}
        if require_citations and not rationale_citations(citations or ()):
            return {**record, "status": "invalid_ballot", "completion_issue": "citation_required"}
    return {
        **record,
        "status": "abstained" if ballot["choice"] is None else "voted",
        "ballot": ballot,
        **({"evidence_requests": requests} if requests else {}),
        **({"evidence_assessment": assessment} if assessment else {}),
        **({"source_citations": citations} if citations is not None else {}),
        **({"citation_offset_corrections": corrections} if corrections else {}),
        **({"citation_entry_corrections": entry_corrections} if entry_corrections else {}),
        **({"duplicate_citation_ordinals": duplicates} if duplicates else {}),
    }


def _record_findings(record: dict, consultation: dict, question: str, entries=None, *, repair_trailing_brace=False) -> dict:
    from wairu.sessions.council_consultation import EXPLANATIONS, FindingCitationRequired, parse_findings
    from wairu.sessions.session_redaction import redact_known_secrets

    if record["status"] != "returned":
        return record
    if record.get("completion_issue") == OUTPUT_BUDGET_EXCEEDED:
        return {**record, "status": "invalid_findings"}
    correction = {}
    try:
        try:
            payload = _read_object(record["response"])
        except json.JSONDecodeError as exc:
            if not repair_trailing_brace or exc.doc[exc.pos:] != "}":
                raise
            payload = _read_object(exc.doc[:exc.pos])
            correction = {"finding_format_correction": "single_trailing_brace"}
        findings = parse_findings(payload, consultation, question, entries)
    except FindingCitationRequired:
        return {**record, "status": "invalid_findings", "completion_issue": "finding_citation_required"}
    except CitationRejection as exc:
        return {**record, "status": "invalid_findings", "completion_issue": "invalid_finding_citation",
                "citation_rejection": {"reason": exc.reason, "citation": exc.number}}
    except (TypeError, ValueError, RecursionError):
        issue = _completion_issue(record) or {"completion_issue": "invalid_findings_format"}
        return {**record, "status": "invalid_findings", **issue}
    sanitized = [
        {**row, **{field: redact_known_secrets(row[field])[:consultation["field_chars"]] for field in EXPLANATIONS}}
        for row in findings
    ]
    return {**record, "status": "consulted", "findings": sanitized, **correction}


def _challenges(items: list, prior: list[dict], visible_prior: list[dict], round_number: int) -> list[dict]:
    if not isinstance(items, list) or len(items) > len(prior):
        raise ValueError("Expected at most one challenge per council seat")
    roster = {record["seat"]: record for record in prior}
    excerpts = {record["seat"]: record for record in visible_prior}
    challenges = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"source", "target", "field", "question"}:
            raise ValueError("Invalid challenge fields")
        if not all(isinstance(value, str) for value in item.values()):
            raise ValueError("Challenge fields must be strings")
        source = roster.get(item["source"])
        target, field, question = item["target"], item["field"], item["question"]
        if not source or source["status"] not in {"voted", "abstained"}:
            raise ValueError("Challenge source has no sealed ballot")
        if target not in roster or target in challenges:
            raise ValueError("Unknown or repeated challenge recipient")
        if field not in _BALLOT_EXPLANATIONS:
            raise ValueError("Challenge must refer to a ballot explanation")
        if not question.strip() or len(question.encode()) > 2048:
            raise ValueError("A challenge needs a question within 2048 UTF-8 bytes")
        excerpt = excerpts[item["source"]]
        omitted = excerpt.get("omitted_narrative_bytes", {}).get(field, 0)
        challenges[target] = {
            **item,
            "source_round": round_number,
            "source_text": excerpt["ballot"][field],
            "source_sha256": contract_digest({"round": round_number, **source}),
            **({"source_omitted_bytes": omitted} if omitted else {}),
        }
    return list(challenges.values())


def _voting_order(seats, reason):
    return {"seats": list(seats), "source": "roster", "reason": reason}


def _facilitator_plan(text, prior, visible_prior, number, *, choose_order):
    result = {"status": "invalid_challenges", "challenges": []}
    seats = [row["seat"] for row in prior]
    if choose_order:
        result["voting_order"] = _voting_order(seats, "invalid_reply")
    try:
        obj = _read_object(text)
        fields = {"challenges", "order", "reason"} if choose_order else {"challenges"}
        if obj.keys() - fields:
            raise ValueError("Unexpected facilitator response fields")
        if choose_order:
            order, reason = obj.get("order"), obj.get("reason")
            if (
                isinstance(order, list) and len(order) == len(seats) and all(isinstance(name, str) for name in order)
                and set(order) == set(seats) and isinstance(reason, str)
                and reason.strip() and len(reason.encode()) <= 600
            ):
                result["voting_order"] = {"seats": order, "source": "facilitator", "reason": reason}
            else:
                result["voting_order"] = _voting_order(seats, "invalid_order")
        result.update(status="published", challenges=_challenges(obj.get("challenges"), prior, visible_prior, number - 1))
    except (ValueError, TypeError, RecursionError) as exc:
        result.update(error=str(exc))
    return result


def _facilitator_material(material, source_round, field_bytes, shared_budget):
    brief = {**material, "source_round": source_round}
    if field_bytes:
        brief["previous_round"] = _excerpt_ballots(material["previous_round"], field_bytes)
    return _limit_ballot_context(brief, shared_budget)


async def _facilitate(
    llm, facilitator, prior, projected, system, number, seat_seconds, guard, publish, *,
    sort_brief_keys, ordinals, source_seal_sequence, output_limit, generation_policy, choose_order=False,
    trace=None, revision=1, attempt=1, guarded_stream=False, schedule=None, writer=None, blind_swarm=None, recovered=None,
    verified_reply_limit=0, check_reply_authority=None, workflow_owned=False, park_budget=None, stored_policy=False,
) -> dict:
    brief = json.dumps(projected, ensure_ascii=False, sort_keys=sort_brief_keys)
    receipt = {
        "source_round": number - 1,
        "for_round": number,
        "requested": facilitator.target,
        "brief_sha256": hashlib.sha256(brief.encode()).hexdigest(),
    }
    if not any(r["status"] in {"voted", "abstained"} for r in prior):
        if choose_order:
            receipt["voting_order"] = _voting_order(ordinals, "no_source_ballots")
        return {**receipt, "status": "no_source_ballots", "challenges": []}
    retain_reply = bool(verified_reply_limit and writer and guard and facilitator.destination_bindings()
                        and not facilitator.openrouter_quote)
    if guarded_stream or facilitator.openrouter_quote or retain_reply:
        receipt["budget_owner"] = guard.owner
    opening = {**receipt, **stored_council_opening(llm, facilitator, stored_policy)}
    if source_seal_sequence is not None:
        opening["source_seal_sequence"] = source_seal_sequence
    started = None
    if recovered:
        reply = recovered.for_start(opening, revision, attempt)
    else:
        started = await publish(f"facilitator-start-{number}", "facilitator.started", opening)
        if not started:
            return None
        if retain_reply and type(started) is int:
            from wairu.sessions.council_text_recovery import retain_council_reply

            retain_council_reply(guard, writer, started, facilitator.record(), verified_reply_limit,
                                 start_kind="facilitator.started", check=check_reply_authority)
        if schedule is not None and type(started) is int:
            schedule = replace(schedule, request_start_seq=started, track_dispatch=True)
        trace_inputs = None
        if trace and trace.captures_council_inputs and type(started) is int and source_seal_sequence is not None:
            from wairu.sessions.trace_council_inputs import facilitator_input_basis

            try:
                trace_inputs = facilitator_input_basis(
                    started, source_seal_sequence, number - 1, projected, ordinals, blind_swarm=blind_swarm,
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                pass  # Optional provenance leaves the admitted request unchanged.
        reply = await _ask(
            llm, facilitator, brief, system, seat_seconds, guard, trace=trace,
            output_limit=output_limit, generation_policy=generation_policy,
            guarded_stream=guarded_stream, schedule=schedule, trace_inputs=trace_inputs,
            provider_capture=(record_provider_outcomes(writer, number - 1, started, start_kind="facilitator.started")
                              if writer else None),
            started_at=started if writer else None,
            stored_text=council_response_recorder(writer, started, facilitator, opening),
            trace_scope={"participant": "facilitator", "round": number, "brief_revision": revision, "attempt": attempt},
        )
    if reply["status"] in {"accounting_pending", "verified_reply_pending", "reply_unconfirmed"} or (
        workflow_owned and reply["status"] in {"budget_unconfirmed", BUDGET_ADMISSION_BUSY}
    ):
        return None
    if park_budget and await park_budget(started, guard, reply):
        return None
    receipt.update(reply)
    receipt["challenges"] = []
    if reply["status"] == "returned":
        if reply.get("completion_issue") == OUTPUT_BUDGET_EXCEEDED:
            receipt["status"] = "invalid_challenges"
            if choose_order:
                receipt["voting_order"] = _voting_order(ordinals, "invalid_reply")
            return receipt
        receipt.update(_facilitator_plan(reply["response"], prior, projected["previous_round"], number,
                                        choose_order=choose_order))
        if receipt["status"] == "invalid_challenges":
            receipt.update(_completion_issue(reply))
    elif choose_order:
        receipt["voting_order"] = _voting_order(ordinals, reply["status"])
    return receipt


async def deliberate(
    llm: Any,
    runtime: Any,
    seats: list[Seat],
    question: str,
    options: list[str],
    seat_seconds: int,
    rounds: int,
    evidence: dict | None,
    writer: JournalWriter | None,
    budget_id: str | None = None,
    facilitator: Seat | None = None,
    *,
    preset: dict | None = None,
    preset_sources: dict | None = None,
    trace: TraceRecorder | None = None,
    review_between_rounds: bool = False,
    previous: CouncilReview | None = None,
    intent: dict | None = None,
    retry_unknown_at: int | None = None,
    retry_request: int | None = None,
    retry_read_timeout: int | None = None,
    source_packet: dict | None = None,
    source_refresh: dict | None = None,
    expected_roster: str | None = None,
    role_selectors: dict[str, str] | None = None,
    guarded_stream: bool = False,
    reviewer_prompts_sha256: str | None = None,
    workflow_effect: dict | None = None,
    finding_review: dict | None = None,
    item_budget_nusd: int | None = None,
    wait_for_peer_reservations: bool = False,
    order: str = "concurrent",
    knowledge: str = "previous-round",
    poll: dict | None = None,
    evidence_requests: bool = False,
    decision_method: str | None = None,
    conversation_id: str | None = None,
    blind_swarm: dict | None = None,
    ballot_audit_seat: str | None = None,
    quorum: dict | None = None,
    require_citations: bool = False,
    max_output_tokens: int | None = None,
    count_reasoning_tokens: bool | None = None,
    reasoning_tokens: int | None = None,
    output_budget_fit: str | None = None,
    context_preflight: bool | None = None,
    fit_darwin_advice: bool | None = None,
    structured_ballots: bool | str | list[str] | None = None,
    line_citations: bool | None = None,
    constrain_line_citations: bool | None = None,
    strict_numbered_ballots: bool | None = None,
    constrain_finding_lines: bool | None = None,
    constrain_question_quotes: bool | None = None,
    verified_reply_max_bytes: int | None = None,
    reserve_output_context: bool | None = None,
    refit_output_on_context_refusal: bool | None = None,
    tokenizer_seat_time_fraction: float | None = None,
    prior_ballot_field_bytes: int | None = None,
    peer_ballot_field_bytes: int | None = None,
    facilitator_ballot_field_bytes: int | None = None,
    shared_ballot_budget_bytes: int | None = None,
    include_prior_ballot_tally: bool | None = None,
    include_prior_citation_feedback: bool | None = None,
    citation_feedback_version: int | None = None,
    include_prior_output_feedback: bool | None = None,
    output_feedback_version: int | None = None,
    enforce_output_budget: bool | None = None,
    ballot_field_chars: int | None = None,
    ballot_max_citations: int | None = None,
    deduplicate_citations: bool | None = None,
    fit_model_output: bool | None = None,
    require_quote_citation_array: bool | None = None,
    correct_citation_entries: bool | None = None,
    stop_on_transport_failure: bool | None = None,
    stop_after_stable_rounds: int | None = None,
    hold_read_timeouts: bool | None = None,
    ballot_retry: dict | None = None,
    max_parallel: int | None = None,
    provider_checkpoint_batch_size: int | None = None,
    seat_receipt_batch_size: int | None = None,
    private_call=None,
    consultation: dict | None = None,
    capacity_owner: JournalWriter | None = None,
    journal_lifetime: AsyncExitStack | None = None,
    stop_after_current_round: bool = False,
    deferred_voters: frozenset[str] = frozenset(),
) -> dict:
    from wairu.sessions.council_consultation import (
        bounded_findings, consultation_round, findings_response_format,
        prior_finding_refs, prompt_finding_format, require_consultation_packet, retain_verified_findings,
        scoped_prior_findings, valid_consultation,
    )
    from wairu.sessions.council_polls import require_poll_parent, require_poll_voters

    if previous:
        ballot_retry = previous.opened.get("ballot_retry")
    retry_parent, retry_ballots = None, {}
    if ballot_retry:
        from wairu.sessions.council_ballot_retry import load_ballot_retry_parent

        if writer is None:
            raise ValueError("Ballot retry requires a recorded Council")
        with writer.journal.transaction() as db:
            retry_parent, retry_ballots = load_ballot_retry_parent(db, writer.workspace, ballot_retry)
    if previous:
        consultation = previous.opened.get("consultation")
    admitted_preset = previous.opened.get("preset") if previous else preset
    preset_sources = previous.opened.get("preset_sources") if previous else preset_sources
    if preset_sources is not None:
        from wairu.sessions.council_presets import validate_preset_sources

        validate_preset_sources(admitted_preset, preset_sources)
    memory_policy = (admitted_preset or {}).get("seat_memory")
    if memory_policy and not (consultation and private_call and writer and budget_id):
        raise ValueError("Council seat memory requires a budgeted, recorded private consultation.")
    if consultation is not None and (
        not valid_consultation(consultation) or private_call is None or writer is None or options
        or facilitator or quorum or evidence or evidence_requests or poll or workflow_effect or finding_review
        or require_citations or decision_method or intent or source_refresh
        or (previous.knowledge if previous else knowledge) != "previous-round"
    ):
        raise ValueError("A consultation needs its recorded private brief and an independent or previous-round roster")
    if consultation is not None:
        if "source_sha256" in consultation:
            require_consultation_packet(
                source_packet, consultation["source_sha256"], (seat.name for seat in seats),
                require_source_citations=consultation.get("require_source_citations", False),
                conversation=private_call.effect["parent"],
            )
        elif source_packet is not None:
            raise ValueError("Sources require a recorded consultation grant.")
    poll = previous.opened.get("poll") if previous else poll
    max_parallel = council_parallelism(
        previous.opened.get("max_parallel", LEGACY_COUNCIL_PARALLEL) if previous else max_parallel,
    )
    if previous:
        provider_checkpoint_batch_size = previous.opened.get("provider_checkpoint_batch_size")
    if provider_checkpoint_batch_size is None:
        provider_checkpoint_batch_size = DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE
    if type(provider_checkpoint_batch_size) is not int or provider_checkpoint_batch_size < 1:
        raise ValueError("Council provider_checkpoint_batch_size must be a positive integer")
    if previous:
        seat_receipt_batch_size = previous.opened.get("seat_receipt_batch_size", 1)
    if seat_receipt_batch_size is None:
        seat_receipt_batch_size = 8
    if type(seat_receipt_batch_size) is not int or seat_receipt_batch_size < 1:
        raise ValueError("Council seat_receipt_batch_size must be a positive integer")
    if writer is None or private_call or workflow_effect or budget_id:
        seat_receipt_batch_size = 1
    if previous:
        quorum = previous.opened.get("quorum")
        require_citations = previous.require_citations
    elif preset is not None:
        if quorum is not None and quorum != preset.get("quorum"):
            raise ValueError("The selected council preset supplies its quorum")
        quorum = preset.get("quorum")
    if quorum is not None:
        quorum = council_quorum(quorum, [seat.name for seat in seats])
    decision_method = previous.opened.get("decision_method") if previous else decision_method
    blind_swarm = previous.opened.get("blind_swarm") if previous else blind_swarm
    blind_protocol = None
    blind_origins = {}
    legacy_refresh = set()
    prior_source_packet = None
    if blind_swarm is not None:
        if writer is None:
            raise ValueError("Blind swarm evidence requires a recorded council")
        validate_blind_swarm(evidence, blind_swarm)
        if previous:
            blind_protocol = previous.opened["source_protocol"]
        elif has_checked_values(source_packet):
            blind_protocol = CHECKED_RESULT_VALUES_PROTOCOL
        elif has_checked_grants(source_packet):
            blind_protocol = CHECKED_PASSAGE_LINES_PROTOCOL
        else:
            blind_protocol = (
                SCOPED_BLIND_BALLOTS_PROTOCOL if source_packet and source_packet.get("worker_reads") else BLIND_SWARM_PROTOCOL
            )
        if blind_protocol in LINKED_BLIND_SWARM_PROTOCOLS:
            blind_origins = finding_origins(blind_swarm)
            if blind_protocol in CHECKED_BLIND_BALLOTS_PROTOCOLS:
                validate_checked_grants(source_packet, blind_origins)
            if source_refresh and previous and intent:
                from wairu.sessions.council_sources import packet_at

                prior_source_packet = packet_at(previous.events, intent["seal_seq"])
        if blind_protocol == LINKED_BLIND_SWARM_PROTOCOL and previous:
            legacy_refresh = {seat for event in previous.events if event["kind"] == "owner.decided"
                              for seat in event["body"].get("applied_sources", {}).get("review_seats", ())}
    linked_ballots = blind_protocol in LINKED_BLIND_SWARM_PROTOCOLS
    evidence_requests = previous.opened.get("evidence_requests") == REQUEST_PROTOCOL if previous else evidence_requests
    if evidence_requests and writer is None:
        raise ValueError("Evidence requests require a recorded council")
    required_rationale = (source_packet or {}).get("required_rationale", {})
    if required_rationale and not require_citations:
        raise ValueError("Required rationale passages need the recorded citation policy")
    citation_policy = REQUIRED_RATIONALE_POLICY if required_rationale else RATIONALE_CITATION_POLICY
    if require_citations:
        if writer is None:
            raise ValueError("Required rationale citations need a recorded council")
        require_citation_sources(source_packet, (seat.name for seat in seats))
    answer_request = poll.get("answer_request", {}).get("request") if poll else None
    order = previous.opened.get("order", "concurrent") if previous else order
    ordered = council_order(order, facilitator, rounds) != "concurrent"
    choose_order = order == "facilitator"
    knowledge = previous.knowledge if previous else knowledge
    latest = council_knowledge(knowledge, order) == "latest"
    if review_between_rounds and (writer is None or (not previous and rounds < 2)):
        raise ValueError("Owner review requires recording and at least two rounds")
    if facilitator and rounds < 2:
        raise ValueError("A facilitator needs at least two council rounds")
    _require_engine_admission(seats, facilitator, budget_id)
    uses_darwin = any(seat.engine == "darwin" for seat in seats)
    if uses_darwin and writer is None:
        raise ValueError("Darwin Council seats require --record or a recorded parent session")
    pooled = any(seat.pool_name for seat in seats) or bool(facilitator and facilitator.pool_name)
    if pooled and not (previous or (guarded_stream and budget_id and writer)):
        raise ValueError("Council pools require --budget, --guarded-stream and a journal")
    profiled = bool(evidence and evidence.get("reviewer_profile_sha256"))
    worktree_review = bool(evidence and evidence.get("schema") == WORKTREE_REVIEW_SCHEMA)
    focused_views = (
        {seat.name: focused_review_view(evidence, seat.name) for seat in seats}
        if worktree_review and "focus" in evidence else {}
    )
    workflow_owned = workflow_effect is not None
    finding_owned = previous.finding_owned if previous else finding_review is not None
    if decision_method:
        if (writer is None or order != "fixed" or latest or poll or workflow_owned or finding_owned or worktree_review
                or review_between_rounds or intent or source_refresh or preset or quorum
                or rounds != method_rounds(decision_method, len(seats), facilitator is not None)):
            raise ValueError("Decision methods require their recorded fixed assessment stages")
        validate_method_inputs(decision_method, source_packet, seats, facilitator)
    if poll and (writer is None or order != "fixed" or rounds != 1 or latest or facilitator
                 or workflow_owned or profiled or finding_owned or quorum):
        raise ValueError("A named poll requires one recorded independent round with its frozen voters")
    if finding_owned and not previous and (
        not guarded_stream or writer is None or expected_roster is None
        or workflow_owned or profiled or review_between_rounds or latest
    ):
        raise ValueError("A Tower finding council requires its reviewed independent roster and budget")
    if item_budget_nusd is not None and not (workflow_owned and writer and budget_id):
        raise ValueError("Item spending limits require a recorded workflow council and shared budget")
    if workflow_owned and (
        not guarded_stream or writer is None or expected_roster is None
        or review_between_rounds or intent or source_packet
    ):
        raise ValueError("A workflow council requires its original guarded roster and brief")
    git_revisions = bool(source_packet and source_packet["schema"] == GIT_REVISIONS_SCHEMA)
    research_version = research_protocol(source_packet)
    research_sources = research_version is not None
    citation_offset_policy = (previous.opened.get("citation_offset_policy") if previous else
                              CITATION_OFFSET_POLICY if source_packet else None)
    generation_requested = any(value is not None for value in (
        max_output_tokens, count_reasoning_tokens, reasoning_tokens, output_budget_fit, context_preflight,
        fit_darwin_advice, structured_ballots, line_citations,
        constrain_line_citations, strict_numbered_ballots, constrain_finding_lines, constrain_question_quotes,
        reserve_output_context, refit_output_on_context_refusal, tokenizer_seat_time_fraction,
        verified_reply_max_bytes,
        prior_ballot_field_bytes, peer_ballot_field_bytes, facilitator_ballot_field_bytes, include_prior_ballot_tally,
        shared_ballot_budget_bytes,
        include_prior_citation_feedback, citation_feedback_version, include_prior_output_feedback, output_feedback_version,
        ballot_field_chars, ballot_max_citations,
        deduplicate_citations, fit_model_output, require_quote_citation_array, correct_citation_entries,
        stop_on_transport_failure, enforce_output_budget, hold_read_timeouts, stop_after_stable_rounds,
    ))
    if previous and generation_requested:
        raise ValueError("A continued council uses its saved generation policy")
    if enforce_output_budget is None and expected_roster is None:
        enforce_output_budget = True
    if not (previous or ballot_retry) and expected_roster is None:
        from wairu.config import load_default_config

        defaults = load_default_config()["wairu"]["council"]
        if output_budget_fit is None:
            output_budget_fit = defaults["output_budget_fit"]
        if peer_ballot_field_bytes is None:
            peer_ballot_field_bytes = defaults["peer_ballot_field_bytes"]
        if facilitator_ballot_field_bytes is None:
            facilitator_ballot_field_bytes = defaults["facilitator_ballot_field_bytes"]
        if shared_ballot_budget_bytes is None:
            shared_ballot_budget_bytes = defaults["shared_ballot_budget_bytes"]
    generation_policy = (previous.opened.get("generation_policy") if previous else
                         council_generation_policy(max_output_tokens, count_reasoning_tokens, reasoning_tokens,
                                                   context_preflight, structured_ballots, line_citations,
                                                   output_budget_fit=output_budget_fit,
                                                   fit_darwin_advice=fit_darwin_advice,
                                                   constrain_line_citations=constrain_line_citations,
                                                   strict_numbered_ballots=strict_numbered_ballots,
                                                   constrain_finding_lines=constrain_finding_lines,
                                                   constrain_question_quotes=constrain_question_quotes,
                                                   verified_reply_max_bytes=verified_reply_max_bytes,
                                                   reserve_output_context=reserve_output_context,
                                                   refit_output_on_context_refusal=refit_output_on_context_refusal,
                                                   tokenizer_seat_time_fraction=tokenizer_seat_time_fraction,
                                                   prior_ballot_field_bytes=prior_ballot_field_bytes,
                                                   peer_ballot_field_bytes=peer_ballot_field_bytes,
                                                   facilitator_ballot_field_bytes=facilitator_ballot_field_bytes,
                                                   shared_ballot_budget_bytes=shared_ballot_budget_bytes,
                                                   include_prior_ballot_tally=include_prior_ballot_tally,
                                                   include_prior_citation_feedback=include_prior_citation_feedback,
                                                   citation_feedback_version=citation_feedback_version,
                                                   include_prior_output_feedback=include_prior_output_feedback,
                                                   output_feedback_version=output_feedback_version,
                                                   ballot_field_chars=ballot_field_chars,
                                                   ballot_max_citations=ballot_max_citations,
                                                   deduplicate_citations=deduplicate_citations,
                                                   require_citations=require_citations,
                                                   require_quote_citation_array=require_quote_citation_array,
                                                   correct_citation_entries=correct_citation_entries,
                                                   stop_on_transport_failure=stop_on_transport_failure,
                                                   stop_after_stable_rounds=stop_after_stable_rounds,
                                                   hold_read_timeouts=hold_read_timeouts,
                                                   enforce_output_budget=enforce_output_budget,
                                                   fit_model_output=fit_model_output if fit_model_output is not None
                                                   else expected_roster is None)
                         if generation_requested or not expected_roster else None)
    hold_read_timeouts = (generation_policy or {}).get("hold_read_timeouts", False)
    if hold_read_timeouts and (
        writer is None or ordered or budget_id or guarded_stream or uses_darwin or pooled or private_call
        or profiled or workflow_owned or finding_owned or decision_method or poll or facilitator
        or (previous and previous.stream_transport)
    ):
        raise ValueError("Holding read timeouts requires a standalone recorded concurrent Lite Council without a shared budget")
    stored_policy = council_openai_policy(llm, previous, eligible=writer is not None and not (
        budget_id or guarded_stream or uses_darwin or pooled or private_call or profiled or workflow_owned
        or finding_owned or hold_read_timeouts or decision_method or poll or ballot_retry or consultation
    ))
    line_citations = (generation_policy or {}).get("line_citations", False)
    ballot_field_chars = (generation_policy or {}).get("ballot_field_chars", 0)
    ballot_max_citations = (generation_policy or {}).get("ballot_max_citations", 0)
    if required_rationale:
        require_citation_sources(source_packet, (seat.name for seat in seats), max_citations=ballot_max_citations)
    if source_packet and (line_citations or consultation):
        from wairu.sessions.council_sources import require_display_windows

        require_display_windows()
    owner_review = writer is not None
    pause_between_rounds = (
        False if profiled or workflow_owned or finding_owned
        else previous.opened.get("pause_between_rounds", review_between_rounds) if previous
        else review_between_rounds
    )
    stable_rounds = (generation_policy or {}).get("stop_after_stable_rounds", 0)
    if stable_rounds and (
        not owner_review or rounds < 2 or pause_between_rounds or profiled or workflow_owned or finding_owned
        or private_call or consultation or decision_method or ballot_retry or poll
    ):
        raise ValueError("Stable-round stopping requires an automatic recorded standalone voting council")
    transport = previous.stream_transport if previous else (
        POOLED_STREAM_TRANSPORT if pooled else SCHEDULED_STREAM_TRANSPORT if guarded_stream else None
    )
    guarded_stream = transport is not None
    scheduled = transport in {SCHEDULED_STREAM_TRANSPORT, POOLED_STREAM_TRANSPORT, MANAGED_OPENROUTER_STREAM_TRANSPORT}
    if previous:
        system = previous.opened["voter_system"]
        facilitator_system = previous.opened.get("facilitator_system")
        roles = previous.opened.get("voter_roles", {})
    elif retry_parent:
        system = retry_parent["voter_system"]
        facilitator_system = None
        roles = retry_parent.get("voter_roles", {})
    else:
        saved_prompt = await asyncio.to_thread(private_call.voter_prompt, writer) if private_call else None
        if saved_prompt is not None:
            system, roles = saved_prompt["base"], saved_prompt["roles"]
        else:
            system = voter_system(runtime, knowledge, evidence_requests=evidence_requests, decision_method=decision_method,
                                  require_citations=require_citations, line_citations=line_citations,
                                  consultation=consultation is not None, sourced_consultation=bool(consultation and source_packet),
                                  require_source_citations=bool(consultation and consultation.get("require_source_citations")))
            if workflow_owned:
                system += WORKFLOW_EVIDENCE_GUIDANCE
            try:
                roles = voter_roles(runtime, role_selectors or {}, system)
            except ValueError as exc:
                if expected_roster:
                    raise CouncilRosterChanged(f"Could not confirm the inspected voting roles. {exc}") from exc
                raise
        facilitator_system = render_facilitator_system(runtime, order) if facilitator else None
        if workflow_owned and facilitator_system is not None:
            facilitator_system += WORKFLOW_EVIDENCE_GUIDANCE
        if (profiled or workflow_owned or finding_owned) and (
            reviewer_prompts_digest(system, facilitator_system) != reviewer_prompts_sha256
        ):
            profile = "workflow" if workflow_owned else "finding" if finding_owned else "worktree"
            raise CouncilRosterChanged(f"The pinned {profile} review instructions changed")
    if guarded_stream and not budget_id:
        raise ValueError("Guarded council streaming requires a shared budget")
    if scheduled and writer is None:
        raise ValueError("Scheduled council streaming requires a coordination journal")
    seat_memories = {}
    if memory_policy:
        from wairu.sessions.council_memory import (
            CouncilMemory,
            check_council_memory_spaces,
            council_memory_policy,
        )

        if council_memory_policy(memory_policy, admitted_preset["roles"]) != memory_policy:
            raise ValueError("The Council memory limits differ from the admitted preset.")
        if not previous:
            await asyncio.to_thread(check_council_memory_spaces, writer.journal, writer.workspace, memory_policy, roles)
        seat_memories = {
            name: CouncilMemory(writer.journal, writer.workspace, roles[name]["persona"], space, memory_policy)
            for name, space in memory_policy["spaces"].items()
        }
    bind_decision_destinations = bool((poll and budget_id) or decision_method)
    # SQLite canonicalizes journal keys. Bind the wire encoding so a restored challenge
    # or swarm packet produces the same bytes as its first delivery.
    sort_brief_keys = (
        previous.opened.get("brief_encoding") == "sorted-json-v1"
        if previous
        else owner_review
    )
    consultation_brief = {key: value for key, value in (consultation or {}).items() if key != "record_prior_findings"}
    material = {"question": question, **({"consultation": consultation_brief} if consultation else {"options": options})}
    previous_consultation_records = []
    previous_consultation_round = 0
    retained_consultation_findings = {}
    retain_consultation_citations = bool(consultation and consultation.get("retain_verified_findings"))
    record_consultation_findings = bool(consultation and consultation.get("record_prior_findings"))

    def share_prior(records, number):
        nonlocal previous_consultation_round
        if consultation:
            shareable = [record for record in records if record["seat"] not in seat_memories]
            if source_packet:
                previous_consultation_records[:] = shareable
                previous_consultation_round = number
                if retain_consultation_citations:
                    retain_verified_findings(retained_consultation_findings, shareable, number)
            else:
                material["previous_findings"] = bounded_findings(shareable, consultation, redact=False)
        else:
            material["previous_round"] = ballot_projection(records)

    if previous and retain_consultation_citations:
        for event in previous.seals:
            seal = event["body"]
            share_prior(seal["decision"]["seats"], seal["round"])

    if evidence is not None:
        material["review_evidence"] = evidence
    schedule_owner = writer or capacity_owner
    council_id = schedule_owner.id if schedule_owner else (trace.council_id if trace else uuid.uuid4().hex)
    preview = previous.opened.get("roster_preview") if previous else None
    output_limit = (previous.opened.get("generation_output_limit") if previous and generation_policy else
                    preview["output_token_limit"] if preview else
                    generation_policy["max_output_tokens"] if generation_policy else None)
    budget_limit = None
    scoped_budget_limit = None
    if budget_id:
        ledger = BudgetLedger(
            writer.journal if writer else default_journal(),
            writer.workspace if writer else str(Path.cwd().resolve()),
            owner_limit=(council_owner_prefix(council_id), item_budget_nusd) if item_budget_nusd is not None else None,
            wait_for_peer_reservations=wait_for_peer_reservations,
        )
        balance = await asyncio.to_thread(ledger.status, budget_id)
        effective = council_budget_output_limit(balance)
        if previous is None:
            budget_limit = effective
            scoped_budget_limit = balance.get("council_output_token_limit")
            seats, facilitator, output_limit = await prepare_managed_council(
                llm, seats, facilitator, budget_limit, requested_limit=output_limit,
                structured_ballots=(generation_policy or {}).get("structured_ballots", False),
            )
        else:
            budget_limit = previous.opened.get("council_output_token_limit", balance["output_token_limit"])
            if budget_limit > effective:
                raise ValueError("The recorded Council ceiling exceeds the current budget authority")
            output_limit = output_limit or min(_LEGACY_OUTPUT_TOKENS, budget_limit)
            if output_limit > budget_limit:
                raise ValueError("The recorded council output limit exceeds the workspace budget's limit")
    managed = any(seat.openrouter_quote for seat in seats) or bool(facilitator and facilitator.openrouter_quote)
    if managed:
        if writer is None or not budget_id:
            raise ValueError("Managed OpenRouter spending requires a recorded council and --budget")
        if guarded_stream:
            if profiled or workflow_owned or finding_owned:
                raise ValueError("Managed OpenRouter streams require a direct council opening")
            transport = MANAGED_OPENROUTER_STREAM_TRANSPORT
        sort_brief_keys = True
    stored_requests = await asyncio.to_thread(stored_council_requests, previous) if previous and stored_policy else {}
    pending_requests = previous.unconfirmed() if stored_requests else []
    stored_requests = {item["started_seq"]: stored_requests[item["started_seq"]] for item in pending_requests
                       if item["started_seq"] in stored_requests}
    has_unknown_peer = len(pending_requests) > len(stored_requests)
    plain_recovery = bool(stored_requests and retry_unknown_at is None and retry_request is None)
    if stored_requests and retry_unknown_at is not None and (
        retry_request is None or retry_request in stored_requests
    ):
        raise ValueError("Resume the accepted OpenAI Council response before retrying")
    replay_only = previous is not None and (
        previous.needs_no_provider() or (stop_after_current_round and previous.ready_to_seal())
    )
    review_seats = (
        set(source_refresh["review_seats"]) if source_refresh else {s.name for s in seats}
    )
    review_seats.difference_update(retry_ballots)
    retained_routes, facilitator_settled = (
        previous.settled_routes(current_round_only=stop_after_current_round) if previous else (set(), False)
    )
    parked_workflow_seats = (
        previous.parallel_budget_waiters() if previous and workflow_owned and retry_unknown_at is None
        and retry_request is None and retry_read_timeout is None else set()
    )
    if deferred_voters and (
        previous is None or previous.ordered or not stop_after_current_round or facilitator
        or retry_unknown_at is not None or retry_request is not None or intent is not None
        or not deferred_voters <= review_seats - retained_routes
    ):
        raise ValueError("Only pending independent voters may be deferred")
    retained_routes.update(deferred_voters)
    retained_routes.update(parked_workflow_seats)
    live_facilitator = facilitator if not facilitator_settled else None
    if previous is not None and retry_request is not None:
        role, name = previous.retry_participant(retry_request)
        retained_routes.update(seat.name for seat in seats if seat.name != name)
        live_facilitator = facilitator if role == "facilitator" else None
    if stored_requests:
        recovering = [item for item in pending_requests if item["started_seq"] in stored_requests]
        retained_routes.update(item["seat"] for item in recovering if item["role"] == "seat")
        if any(item["role"] == "facilitator" for item in recovering):
            live_facilitator = None
        if plain_recovery and has_unknown_peer:
            retained_routes.update(seat.name for seat in seats)
            live_facilitator = None
    route_checks = review_seats - retained_routes
    scheduler = None
    configured_only = not (scheduled or managed)
    has_effort = any(seat.effort is not None for seat in seats) or (facilitator is not None and facilitator.effort is not None)
    if not replay_only and review_seats:
        if managed and guarded_stream and getattr(llm, "supports_managed_openrouter_streams", False) is not True:
            raise ValueError("This llmcore build cannot stream a managed OpenRouter quote")
        if source_packet:
            passage_type()
        if "target" not in inspect.signature(llm.chat).parameters or not callable(
            getattr(llm, "chat_with_usage", None)
        ):
            raise ValueError("This llmcore build must support pinned targets and chat_with_usage.")
        if budget_id:
            require_guarded_chat(llm, stream=guarded_stream, scheduled=scheduled)
        if schedule_owner is not None:
            candidate = RouteScheduler(schedule_owner.journal, schedule_owner.workspace)
            if not configured_only or (not guarded_stream and (
                any(stored_requests.values()) or capacity_owner is not None
                or await asyncio.to_thread(candidate.has_configured_limits)
            )):
                if configured_only and "request_schedule" not in inspect.signature(llm.chat_with_usage).parameters:
                    raise ValueError("Configured Council route limits require llmcore buffered request scheduling")
                scheduler = candidate
        if expected_roster is not None or (
            (managed or guarded_stream or ordered or has_effort or quorum or require_citations or uses_darwin or ballot_retry)
            and previous is None
        ):
            try:
                live_efforts = await council_effort_catalogs(
                    llm, [seat for seat in seats if seat.name not in retry_ballots
                          and seat.name not in retained_routes], live_facilitator,
                )
                retained_rows = {
                    (row["role"], row["name"]): row for row in (preview or {}).get("seats", ())
                    if (row["role"] == "voter" and row["name"] in retained_routes)
                    or (row["role"] == "facilitator" and live_facilitator is None)
                }
                binding_required = bind_decision_destinations or workflow_owned or finding_owned or bool(
                    evidence and evidence.get("reviewer_profile_version") == 2
                )
                independent_stream = (
                    previous is None and owner_review and not pause_between_rounds and not ordered
                    and facilitator is None and guarded_stream and all(seat.provider for seat in seats)
                )
                seats, facilitator, preview = reviewed_council_roster(
                    llm, seats, facilitator, rounds, budget_id, output_limit, roles=roles,
                    generation_policy=generation_policy, workspace_output_limit=budget_limit,
                    order=order, knowledge=knowledge, guarded_stream=guarded_stream, quorum=quorum,
                    evidence_requests=evidence_requests, decision_method=decision_method,
                    decision_prompts_sha256=(reviewer_prompts_digest(system, facilitator_system) if decision_method else None),
                    bind_destinations=(
                        True if binding_required else
                        None if expected_roster or ballot_retry or hold_read_timeouts or independent_stream
                        or stored_policy else False
                    ),
                    expected=expected_roster, live_efforts=live_efforts, require_citations=require_citations,
                    max_parallel=max_parallel, required_rationale=required_rationale, carried_seats=retry_ballots,
                    retained_rows=retained_rows,
                )
            except ValueError as exc:
                if expected_roster is not None:
                    raise CouncilRosterChanged(f"Could not confirm the inspected roster. {exc}") from exc
                raise
            if roles:
                preview["ballot_instructions"] = system
            if expected_roster is not None and preview["sha256"] != expected_roster:
                raise CouncilRosterChanged(
                    "Preview the roster again.\nThe voting order or knowledge differs, the quorum changed, or a route, "
                    "destination, role, price, request limit, transport or citation policy changed."
                )
        elif preset or owner_review or roles or has_effort:
            live_efforts = await council_effort_catalogs(
                llm, [seat for seat in seats if seat.name in route_checks], live_facilitator if not source_refresh else None,
            )
            optional_destination = (
                None if previous is None and owner_review and (not pause_between_rounds or stored_policy)
                and callable(getattr(llm, "preview_chat_destination", None)) else False
            )
            pinned = [
                seat.pin(llm, output_limit if budget_id else None, guarded_stream=guarded_stream, live_efforts=live_efforts,
                         bind_destinations=bind_decision_destinations or bool(seat.destination_bindings())
                         or optional_destination, retain_direct_phases=bool(
                             not previous and budget_id and (generation_policy or {}).get("verified_reply_max_bytes")
                         ))
                if seat.name in route_checks else seat
                for seat in seats
            ]
            moderator = (
                facilitator.pin(llm, output_limit if budget_id else None, guarded_stream=guarded_stream, live_efforts=live_efforts,
                                bind_destinations=bool(decision_method or facilitator.destination_bindings())
                                or optional_destination)
                if live_facilitator and not source_refresh
                else facilitator
            )
            if previous and (pinned != seats or moderator != facilitator):
                raise ValueError("Configured council routes changed since this roster was admitted")
            seats, facilitator = pinned, moderator
    ballot_seats = [seat for seat in seats if seat.name not in retry_ballots]
    if previous is None and preview is not None:
        generation_policy = preview.get("generation_policy")
    elif not replay_only:
        generation_policy = _admit_ballot_routes(
            llm, ballot_seats, generation_policy, settled=retained_routes,
        )
    catalog_policy = previous.opened.get("model_identity_policy") if previous else None
    catalog_identities = {}
    if not replay_only and not consultation and (previous is None or catalog_policy == VLLM_IDENTITY_POLICY):
        catalog_identities = await vllm_council_catalogs(
            llm, [seat for seat in ballot_seats if seat.name not in retained_routes], timeout=seat_seconds,
        )
        if previous is None and catalog_identities:
            catalog_policy = VLLM_IDENTITY_POLICY
    revision = 1
    first_round = 1
    returned = {}
    return_sequences = {}
    previous_starts = {}
    previous_memory_starts = {}
    ordinals = {seat.name: pos for pos, seat in enumerate(seats, 1)}
    live = owner_review and (previous is None or previous.live)
    generation = None

    async def start_scheduler():
        nonlocal generation
        if scheduler is not None and generation is None:
            generation = schedule_owner.tail + 1
            # The coordinator lease protects these tickets from reaping.
            await schedule_owner.journal.run_write(scheduler.start_generation, schedule_owner.id, generation)

    def check_council_admission(db) -> None:
        fence = db.execute(
            """SELECT kind FROM events WHERE stream=?
            AND kind IN ('owner.paused', 'owner.pause_resolved') ORDER BY seq DESC LIMIT 1""",
            (writer.id,),
        ).fetchone()
        if fence is not None and fence["kind"] == "owner.paused":
            raise SchedulePaused("Council paused before route admission")

    def schedule_for(ordinal: int) -> MemberSchedule | None:
        if scheduler is not None:
            check_pause = check_council_admission if live else None
            return scheduler.bind(
                schedule_owner.id, generation, ordinal, scheduler.clock() + seat_seconds,
                check_admission=check_pause, check_waiting=check_pause, shared_only=configured_only,
            )
        return None

    def schedule_retrieval(name, role):
        return schedule_for(len(seats) + 1 if role == "facilitator" else ordinals[name])

    carried = dict(retry_ballots)
    prior_agenda = None
    prior_facilitator_start = None
    prior_agenda_sequence = None
    attempts = {}
    retry_target = None
    retry_timeout = None
    lookup_only = False
    previous_records = []
    if previous and intent:
        seal = previous.seals[-1]["body"]
        decision = seal["decision"]
        revision = decision["brief_revision"] + int(intent["action"] == "redirect")
        first_round = seal["round"] + 1
        if source_refresh:
            for row in decision["seats"]:
                if row["seat"] in review_seats:
                    continue
                basis = row.get("source_basis", row["source_delivery"]["entries"])
                mapped_basis = [
                    source_refresh["mapping"][key] for key in basis
                    if key in source_refresh["mapping"]
                ]
                origins = {}
                for packet_key, record_key in (
                    ("worker_reads", "source_basis_reads"), ("search_hits", "source_basis_searches"),
                    ("code_receipts", "source_basis_code"),
                ):
                    by_entry = source_packet.get(packet_key, {}).get(row["seat"], {})
                    mapped = {key: by_entry[key] for key in mapped_basis if key in by_entry}
                    if mapped:
                        origins[record_key] = mapped
                carried[row["seat"]] = {
                    **{k: v for k, v in row.items()
                       if k not in {"source_basis_reads", "source_basis_searches", "source_basis_code",
                                    "provider_diagnostics", "citation_entry_corrections"}},
                    **origins,
                    "usage": None,
                    "carried_from": {"round": seal["round"], "seal_seq": intent["seal_seq"]},
                    "source_delivery": {"status": "carried", "entries": []},
                    "source_citations": [
                        {**claim, "entry_id": source_refresh["mapping"][claim["entry_id"]]}
                        for claim in row.get("source_citations", [])
                        if claim["entry_id"] in source_refresh["mapping"]
                    ],
                    "source_basis": mapped_basis,
                }
                if require_citations and row["status"] == "voted":
                    verify_rationale_citations(carried[row["seat"]], source_packet)
        else:
            previous_records = decision["seats"]
            if not retain_consultation_citations:
                share_prior(previous_records, seal["round"])
            material["previous_round_context"] = {
                "question": decision["question"],
                "brief_revision": decision["brief_revision"],
            }
    if previous:
        if previous.automatic and previous.seals and intent is None:
            seal = previous.seals[-1]["body"]
            first_round, revision = seal["round"] + 1, seal["decision"]["brief_revision"]
            previous_records = seal["decision"]["seats"]
            if not retain_consultation_citations:
                share_prior(previous_records, seal["round"])
            material["previous_round_context"] = {"question": seal["decision"]["question"], "brief_revision": revision}
        if active := previous.active_boundary():
            first_round, revision = active["round"], active["brief_revision"]
        if stored_requests:
            await start_scheduler()
            failures = await recover_council_openai(llm, previous, seats, facilitator, schedule_retrieval,
                                                    generation_policy, _complete_recovered_openai, stored_requests,
                                                    parallel=max_parallel)
            if plain_recovery and failures and not has_unknown_peer and len(failures) == len(stored_requests):
                raise ValueError(next(iter(failures.values())))
            lookup_only = plain_recovery and bool(previous.unconfirmed())
        if trace and previous.events[-1]["kind"] == "owner.pause_resolved":
            trace.council_event(
                "owner.pause_resolved", number=first_round, revision=revision, journal_seq=writer.tail,
            )
        tail = writer.tail
        pending_retry = previous.undispatched_retry or {}
        saved_timeout = pending_retry.get("http_read_timeout")
        if retry_read_timeout is not None or saved_timeout is not None:
            if getattr(llm, "supports_single_attempt_chat_read_timeout", False) is not True:
                raise ValueError("This llmcore build cannot guarantee a single read-timeout retry")
            pending = next(
                (request for request in previous.unconfirmed() if request["started_seq"] == retry_request),
                pending_retry.get("request"),
            )
            selected = next((seat for seat in seats if pending and seat.name == pending["seat"]), None)
            if not hold_read_timeouts or selected is None or not _supports_read_timeout_retry(llm, selected):
                raise ValueError("A retry read timeout requires a pinned direct seat with HTTP read-timeout support")
        if not parked_workflow_seats and not lookup_only:
            retry_target = await previous.authorize_retry(
                writer, intent, retry_unknown_at, retry_request, http_read_timeout=retry_read_timeout,
            )
        if retry_target:
            retry_timeout = (previous.undispatched_retry or {}).get("http_read_timeout")
        if trace and writer.tail != tail:
            trace.council_event(
                previous.events[-1]["kind"],
                number=first_round,
                revision=revision,
                journal_seq=writer.tail,
            )
        attempts = previous.attempt_numbers()
        reused = previous.reused_late_ballots()
        if seat_memories:
            previous_memory_starts = {
                event["body"]["seat"]: event["body"] for event in previous.pending_events()
                if event["kind"] == "seat.started" and event["body"]["seat"] in seat_memories
            }
        for event in previous.eligible_events():
            if event["kind"] in {"seat.returned", "seat.carried"}:
                row = event["body"]["record"]
                returned[row["seat"]] = row
                if start := reused.get(event["seq"]):
                    previous_starts[row["seat"]] = start
                if latest and event["kind"] == "seat.returned":
                    return_sequences[row["seat"]] = event["seq"]
            elif (latest or choose_order or blind_swarm is not None or retain_consultation_citations
                  or workflow_owned) and event["kind"] == "seat.started":
                previous_starts[event["body"]["seat"]] = event["body"]
            elif event["kind"] == "facilitator.returned":
                prior_agenda = event["body"]
                prior_agenda_sequence = event["seq"]
            elif event["kind"] == "facilitator.started":
                prior_facilitator_start = event["body"]
    if owner_review:
        material["brief_revision"] = revision
        if previous and (redirect := previous.live_redirect):
            material["redirect_reason"] = redirect["body"]["request"]["reason"]
        elif intent and intent["action"] == "redirect":
            material["redirect_reason"] = intent["reason"]
    source_seal_sequence = previous.seals[-1]["seq"] if previous and previous.seals else None
    voting_pools = {seat.name: seat.pool for seat in seats if seat.pool}
    voting_seats = {seat.name: seat for seat in seats}
    pause_seq = None
    publication = asyncio.Lock()

    def check_pool_charge(db, record, pool):
        proof = record["pool_spend"]
        provider, _, model = record["resolved"].partition(":")
        quote = pool.quote({"provider": provider, "instance": record["configured_instance"], "model": model})
        if proof["price_revision"] != quote["price_revision"] or record["reported_model"] != model:
            raise CouncilChargeChanged("The recorded council charge differs from the serving pool offer")
        try:
            ledger.check_settled(
                db, budget_id, record["budget_owner"], proof["attempt"], model,
                {key: record["usage"][key] for key in ("prompt_tokens", "completion_tokens")},
                quote=quote,
            )
        except ValueError as exc:
            raise CouncilChargeChanged(str(exc)) from exc

    def check_managed_charge(db, record, seat):
        if seat is None or not seat.openrouter_quote:
            return
        from wairu.sessions.openrouter_recovery import check_managed_text_charge, council_phase_owner

        if seat.engine == "darwin":
            phases = record.get("engine_phases", [])
            terminal = record["status"] in {"voted", "abstained", "consulted", "invalid_ballot", "returned"}
            if terminal and (not phases or phases[-1]["phase"] != "council.ballot"):
                raise CouncilChargeChanged("The Darwin Council reply has no final ballot phase")
            for number, phase in enumerate(phases, 1):
                proof = phase.get("managed_charge")
                if proof is None and phase["status"] != "returned":
                    continue
                try:
                    phase_attempt = phase.get("phase_attempt", 1)
                    if type(phase_attempt) is not int or phase_attempt < 1:
                        raise ValueError("Invalid Darwin phase attempt")
                    owner = council_phase_owner(record["budget_owner"], number, phase_attempt)
                    if phase["model_call"] != number or phase["usage"] != proof["usage"]:
                        raise ValueError("The phase receipt does not match the reply")
                    check_managed_text_charge(ledger, db, budget_id, owner, seat.record(), proof)
                except (KeyError, TypeError, ValueError) as exc:
                    raise CouncilChargeChanged("The recorded charge no longer confirms the Darwin phase") from exc
            return
        proof = record.get("openrouter_spend")
        if proof is None and record["status"] not in {
            "voted", "abstained", "published", "invalid_ballot", "invalid_challenges", "returned",
        }:
            return
        try:
            check_managed_text_charge(ledger, db, budget_id, record["budget_owner"], seat.record(), record)
        except (KeyError, TypeError, ValueError) as exc:
            raise CouncilChargeChanged("The recorded managed charge no longer confirms this council reply") from exc

    def record_managed_return(db, record, seat):
        check_managed_charge(db, record, seat)
        if seat and seat.openrouter_quote and (owner := record.get("budget_owner")):
            if seat.engine == "darwin":
                ledger.discard_text_completions(db, budget_id, f"{owner}/phase/", by_prefix=True)
            else:
                ledger.discard_text_completions(db, budget_id, owner)

    retain_verified_reply = (generation_policy or {}).get("verified_reply_max_bytes", 0) if budget_id and writer else 0
    check_reply_authority = partial(private_call.require_current, workspace=writer.workspace) if private_call else None
    if workflow_effect:
        check_reply_authority = partial(require_parent, child=writer, effect=workflow_effect)

    def original_billed_vote(record):
        if not record.get("carried_from"):
            return record
        name = record["seat"]
        if carried.get(name) != record:
            raise CouncilChargeChanged("The carried council vote differs from its accepted source refresh")
        # Chase seal links in descending sequence order to the row that incurred the charge.
        for seal in reversed(previous.seals):
            if record["carried_from"] != {"round": seal["body"]["round"], "seal_seq": seal["seq"]}:
                continue
            record = next((row for row in seal["body"]["decision"]["seats"] if row["seat"] == name), None)
            if record is None:
                break
            if not record.get("carried_from"):
                return record
        raise CouncilChargeChanged("The carried council vote has no original sealed receipt")

    if poll:
        require_poll_voters(poll, seats)

    pending_seat_receipts = deque()
    paused_starts = {"seat.started", "seat.phase_started", "seat.carried", "facilitator.started", "round.sealed"}
    paused_returns = {"seat.returned", "seat.phase_returned", "facilitator.returned"}

    async def publish_live(events, before_insert=None):
        nonlocal pause_seq
        while True:
            ready = [
                (command, kind, {**body, "late_at": pause_seq} if pause_seq is not None and kind in paused_returns else body)
                for command, kind, body in events
                if pause_seq is None or (
                    kind not in paused_starts and not (
                        kind in paused_returns and body.get("record", body).get("openai_response_accepted")
                    )
                )
            ]
            if not ready:
                return [(False, body) for _, _, body in events]
            tail = writer.tail
            try:
                if len(ready) == 1:
                    sequences = [await writer.record(
                        *ready[0], **({"before_insert": before_insert} if before_insert else {}),
                    )]
                else:
                    sequences = await writer.record_group(ready)
            except JournalConflict:
                snapshot = await asyncio.to_thread(CouncilReview.read, writer)
                if snapshot.events[-1]["seq"] <= tail or not snapshot.pause:
                    raise
                writer.tail = snapshot.events[-1]["seq"]
                pause_seq = snapshot.pause["seq"]
                if trace:
                    trace.council_event(
                        "owner.paused", number=snapshot.pause["body"]["round"], revision=revision,
                        journal_seq=pause_seq,
                    )
            else:
                committed = {command: (sequence, body) for (command, _, body), sequence in zip(ready, sequences, strict=True)}
                return [committed.get(command, (False, body)) for command, _, body in events]

    async def publish_ready_seat(event):
        ready = asyncio.get_running_loop().create_future()
        pending_seat_receipts.append((event, ready))
        try:
            async with publication:
                while not ready.done():
                    selected = []
                    while pending_seat_receipts and len(selected) < seat_receipt_batch_size:
                        pending = pending_seat_receipts.popleft()
                        if not pending[1].cancelled():
                            selected.append(pending)
                    try:
                        results, cancelled = await drain_write(publish_live([event for event, _ in selected]))
                    except Exception as exc:
                        for _, waiter in selected:
                            if not waiter.done():
                                waiter.set_exception(exc)
                    else:
                        for (_, waiter), result in zip(selected, results, strict=True):
                            if not waiter.done():
                                waiter.set_result(result)
                        if cancelled:
                            raise cancelled
            return ready.result()
        except asyncio.CancelledError:
            if not ready.cancel() and not ready.cancelled():
                ready.exception()
            raise

    async def publish(command: str, kind: str, body: dict) -> int | bool:
        sequence = None
        if owner_review and kind != "owner.decided":
            body = {**body, "brief_revision": revision}
            role = kind.partition(".")[0]
            if role in {"seat", "facilitator"} and kind != "seat.carried":
                name = body.get("record", body).get("seat")
                attempt = attempts.get((role, name), 1)
                body["attempt"] = attempt
                if attempt > 1:
                    command += f":attempt-{attempt}"
        if writer:
            before_insert = None
            if workflow_effect and kind == "council.opened":
                before_insert = partial(require_council_open, writer=writer, effect=workflow_effect, opened=body)
            elif workflow_effect and kind == "council.closed":
                before_insert = partial(require_parent, child=writer, effect=workflow_effect)
            elif finding_owned and kind == "council.opened":
                from wairu.sessions.tower_finding_councils import require_opening

                before_insert = partial(require_opening, writer=writer, opened=body)
            if pooled and kind in {"seat.returned", "facilitator.returned"}:
                record = body.get("record", body)
                pool = voting_pools.get(record.get("seat")) if kind == "seat.returned" else facilitator.pool
                if pool and "pool_spend" in record:
                    before_insert = partial(check_pool_charge, record=record, pool=pool)
            if managed and kind in {"seat.returned", "facilitator.returned"}:
                record = body.get("record", body)
                seat = voting_seats[record["seat"]] if kind == "seat.returned" else facilitator
                before_insert = partial(record_managed_return, record=record, seat=seat)
            if (retain_verified_reply and kind in {"seat.returned", "facilitator.returned"}
                    and (owner := body.get("record", body).get("budget_owner"))):
                previous_check = before_insert

                def cleanup_verified_reply(db):
                    if previous_check:
                        previous_check(db)
                    ledger.discard_text_completions(db, budget_id, owner)
                    if body.get("record", {}).get("engine") == "darwin":
                        ledger.discard_text_completions(db, budget_id, owner + "/phase/", by_prefix=True)

                before_insert = cleanup_verified_reply
            if (managed or retain_verified_reply) and kind == "council.closed":
                previous_check = before_insert

                def cleanup_council_replies(db):
                    if previous_check:
                        previous_check(db)
                    ledger.discard_text_completions(db, budget_id, council_owner_prefix(council_id), by_prefix=True)

                before_insert = cleanup_council_replies
            if (pooled or managed) and kind == "round.sealed":
                def check_seal(db):
                    for record in body["decision"]["seats"]:
                        record = original_billed_vote(record)
                        if "pool_spend" in record:
                            check_pool_charge(db, record, voting_pools[record["seat"]])
                        if managed:
                            check_managed_charge(db, record, voting_seats[record["seat"]])
                    agenda = body["decision"].get("facilitation")
                    if agenda and "pool_spend" in agenda:
                        check_pool_charge(db, agenda, facilitator.pool)
                    if agenda and managed:
                        check_managed_charge(db, agenda, facilitator)
                before_insert = check_seal
            if private_call and kind == "council.opened":
                before_insert = partial(
                    private_call.require_opening, writer=writer, budget=budget_id, source_packet=source_packet, opening=body,
                )
                body = private_call.with_owner_resume({**body, "private_council": private_call.effect})
            elif private_call and kind in {"seat.started", "seat.phase_started", "facilitator.started"}:
                before_insert = partial(private_call.require_current, workspace=writer.workspace)
                body = private_call.with_owner_resume(body)
            if private_call and kind == "council.closed":
                sequence = await private_call.seal(writer, body, before_insert=before_insert)
            elif live and kind not in {"council.opened", "council.closed"}:
                event = (command, kind, body)
                if seat_receipt_batch_size > 1 and before_insert is None and kind in {"seat.started", "seat.returned"}:
                    sequence, body = await publish_ready_seat(event)
                else:
                    async with publication:
                        [(sequence, body)] = await publish_live([event], before_insert)
                if sequence is False:
                    return False
            elif kind == "council.opened" and (poll or ballot_retry or (source_packet and source_packet.get("search_hits"))):
                def check_opening(db):
                    if poll:
                        require_poll_parent(db, writer=writer, opened=body)
                    if ballot_retry:
                        from wairu.sessions.council_ballot_retry import verify_ballot_retry

                        verify_ballot_retry(writer.id, [{"kind": kind, "body": body}])
                        load_ballot_retry_parent(db, writer.workspace, ballot_retry)
                    if source_packet and source_packet.get("search_hits"):
                        check_search_grants(db, workspace=writer.workspace, packet=source_packet)

                sequence = await writer.record(
                    command, kind, body, before_insert=check_opening,
                )
            else:
                sequence = await writer.record(
                    command, kind, body, **({"before_insert": before_insert} if before_insert else {}),
                )
        if trace:
            record = body.get("record", body)
            usage = record.get("usage") or {}
            trace.council_event(
                kind,
                revision=revision if owner_review else None,
                attempt=body.get("attempt"),
                number=first_round
                if kind == "owner.decided"
                else body.get("round", body.get("for_round")),
                ordinal=ordinals.get(record.get("seat")),
                status=record.get("status") if kind != "seat.carried" else None,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                journal_seq=sequence,
                late_at=body.get("late_at"),
                model_call=body.get("model_call"),
                phase=body.get("phase"),
            )
        return sequence if sequence is not None else True

    if writer and journal_lifetime is not None:
        await journal_lifetime.enter_async_context(writer.journal.retain_wal())
    if previous:
        if intent and not any(e["kind"] == "owner.decided" for e in previous.pending_events()):
            body = {**intent, "applied_sources": source_refresh} if source_refresh else intent
            await publish(f"owner-{intent['operation']}", "owner.decided", body)
    elif writer or trace:
        review_version = 3
        if source_packet:
            review_version = 5 if source_packet.get("worker_reads") else 4
        if roles:
            review_version = 6
        if source_packet and source_packet.get("index"):
            review_version = 8 if source_packet["schema"] == MIXED_SCHEMA else 7
        if source_packet and source_packet.get("search_hits"):
            review_version = 9
        if source_packet and source_packet["schema"] == WORKSPACE_SCHEMA:
            review_version = WORKSPACE_SOURCE_PROTOCOL
        if git_revisions:
            review_version = GIT_REVISIONS_PROTOCOL
        if research_version is not None:
            review_version = research_version
        if managed:
            base_version = MANAGED_OPENROUTER_STREAM_VERSION if guarded_stream else MANAGED_OPENROUTER_VERSION
        elif workflow_owned:
            base_version = WORKFLOW_POOL_COUNCIL_VERSION if pooled else WORKFLOW_COUNCIL_VERSION
        elif finding_owned:
            base_version = FINDING_POOL_COUNCIL_VERSION if pooled else FINDING_COUNCIL_VERSION
        elif profiled:
            base_version = PROFILED_POOL_WORKTREE_VERSION if pooled else PROFILED_WORKTREE_VERSION
        elif owner_review:
            base_version = POOLED_STREAM_VERSION if pooled else SCHEDULED_STREAM_VERSION if scheduled else LIVE_VERSION
        else:
            base_version = 2 if facilitator or preset or trace or guarded_stream else 1
        opening_version = base_version
        if choose_order and owner_review:
            opening_version = FACILITATOR_ORDER_VERSION
        elif ordered and owner_review:
            opening_version = LATEST_KNOWLEDGE_VERSION if latest else ORDERED_VERSION
        policy_version = QUORUM_COUNCIL_VERSION if quorum and owner_review else opening_version
        review_version_number = (CITATION_COVERAGE_VERSION if required_rationale else
                                 CITATION_COUNCIL_VERSION if require_citations else policy_version)
        await publish(
            "open",
            "council.opened",
            {
                "version": BALLOT_RETRY_VERSION if ballot_retry else review_version_number,
                **({"citation_base_version": policy_version, "citation_policy": citation_policy}
                   if require_citations else {}),
                **({"voting_version": opening_version, "quorum": quorum} if quorum and owner_review else {}),
                **({"conversation_id": conversation_id} if conversation_id is not None else {}),
                **({"poll": poll} if poll else {}),
                **({"ballot_retry": ballot_retry, "ballot_retry_base_version": review_version_number} if ballot_retry else {}),
                **({"decision_method": decision_method} if decision_method else {}),
                **({"evidence_requests": REQUEST_PROTOCOL} if evidence_requests else {}),
                **({"blind_swarm": blind_swarm, "passage_protocol": review_version} if blind_swarm is not None else {}),
                **({"ballot_audit_seat": ballot_audit_seat} if ballot_audit_seat is not None else {}),
                **({"order": order, "base_version": base_version} if ordered and owner_review else {}),
                **({"knowledge": knowledge} if latest else {}),
                **({"workflow": workflow_effect} if workflow_owned else {}),
                **({"wait_for_peer_reservations": True} if wait_for_peer_reservations else {}),
                **({"finding_review": finding_review} if finding_owned else {}),
                **({"transport": transport} if transport else {}),
                **({"recover_openai_stored_responses": True} if stored_policy else {}),
                **({"model_identity_policy": catalog_policy} if catalog_policy else {}),
                **(
                    {
                        "owner_parent": writer.parent,
                        "source_protocol": blind_protocol if blind_swarm is not None else review_version,
                        "brief_encoding": "sorted-json-v1",
                        "seat_seconds": seat_seconds,
                        "voter_system": system,
                        "facilitator_system": facilitator_system,
                        "pinned_seats": [s.record() for s in seats],
                        "pinned_facilitator": facilitator.record() if facilitator else None,
                        "pause_between_rounds": pause_between_rounds,
                    }
                    if owner_review
                    else {}
                ),
                **({"source_protocol": review_version} if (git_revisions or research_sources) and not owner_review else {}),
                **({"preset": preset} if preset else {}),
                **({"preset_sources": preset_sources} if preset_sources else {}),
                **({"voter_roles": roles, "ballot_instructions": system,
                    "voter_roles_sha256": contract_digest(roles)} if roles else {}),
                **({"roster_preview": preview} if preview is not None else {}),
                **({"max_parallel": max_parallel} if max_parallel != LEGACY_COUNCIL_PARALLEL else {}),
                **({"provider_checkpoint_batch_size": provider_checkpoint_batch_size} if writer else {}),
                **({"seat_receipt_batch_size": seat_receipt_batch_size} if writer else {}),
                **({"generation_policy": generation_policy, "generation_output_limit": output_limit}
                   if generation_policy else {}),
                **({"council_output_token_limit": scoped_budget_limit} if scoped_budget_limit is not None else {}),
                **({"source_packet": source_packet} if source_packet else {}),
                **({"citation_offset_policy": citation_offset_policy} if citation_offset_policy else {}),
                **(
                    {
                        "facilitator": facilitator.target,
                        "facilitator_system_sha256": hashlib.sha256(
                            facilitator_system.encode()
                        ).hexdigest(),
                    }
                    if facilitator
                    else {}
                ),
                **({"budget_id": budget_id} if budget_id else {}),
                **material,
                **({"consultation": consultation, "options": []} if consultation else {}),
                "round_limit": rounds,
                "roster": [{"seat": seat.name, "target": seat.target} for seat in seats],
                "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            },
        )
    if writer and journal_lifetime is not None:
        await journal_lifetime.enter_async_context(
            batch_provider_checkpoints(writer.journal, provider_checkpoint_batch_size)
        )
    if trace and writer and not workflow_effect:
        await asyncio.to_thread(index_council_capture, writer, trace)
    history = []
    stability_history = [event["body"]["decision"] for event in previous.seals] if stable_rounds and previous else []
    limit = asyncio.Semaphore(max_parallel)
    await start_scheduler()

    async def guard_for(number, attempt, *, seat=None, admission_check=None, attempt_limit=None) -> BudgetGuard | None:
        if budget_id:
            owner = council_request_owner(council_id, number, revision=revision if owner_review else None,
                                          seat=seat, attempt=attempt)
            check = admission_check or (check_council_admission if managed and live else None)
            return await asyncio.to_thread(
                ledger.bind, budget_id, owner,
                output_limit=budget_limit, attempt_limit=attempt_limit,
                check_admission=partial(check_model_admission, prior=check) if workflow_effect else check,
            )
        return None

    def check_model_admission(db, *, prior=None):
        if workflow_effect:
            workflow_start_receipts(db, writer.workspace, workflow_effect, tool="council.review", for_dispatch=True)
        if prior is not None:
            prior(db)

    async def park_budget(started, guard, reply):
        if type(started) is not int or reply["status"] != "budget_denied" or not (denial := reply.get("budget_denial")):
            return False

        class CannotWait(Exception):
            pass

        def confirm(db):
            require_parent(db, child=writer, effect=workflow_effect)
            if not ledger.can_wait_unadmitted_in(db, budget_id, guard.owner, denial):
                raise CannotWait

        try:
            await writer.record(f"budget-wait:{started}:{writer.tail}", REQUEST_BUDGET_WAIT,
                                {"started_seq": started, "denial": denial}, before_insert=confirm)
        except CannotWait:
            return False
        return True

    def check_voter_brief(name, brief_digest, peer_ballots=None, voting_order_sequence=None):
        if prior := previous_starts.get(name):
            if (prior["brief_sha256"] != brief_digest or prior.get("peer_ballots") != peer_ballots
                or prior.get("voting_order_sequence") != voting_order_sequence):
                raise ValueError("The recorded voter brief, order or earlier ballot receipts changed")

    async def consult(
        seat: Seat, brief: str, number: int, peer_ballots: list[dict] | None = None,
        voting_order_sequence: int | None = None,
    ) -> dict | None:
        if seat.name in parked_workflow_seats or seat.name in deferred_voters:
            return None
        memory = seat_memories.get(seat.name)
        if memory is None:
            brief_digest = hashlib.sha256(brief.encode()).hexdigest()
            check_voter_brief(seat.name, brief_digest, peer_ballots, voting_order_sequence)
        if seat.name in returned:
            return returned[seat.name]
        recovered = previous.recovered.get(("seat", seat.name)) if previous and number == first_round else None
        if lookup_only and recovered is None:
            return None
        if seat.name in carried:
            record = carried[seat.name]
            accepted = await publish(
                f"carry:{number}:{seat.name}", "seat.carried", {"round": number, "record": record}
            )
            return record if accepted else None
        if recovered is None and retry_target is not None and retry_target != ("seat", seat.name):
            return None
        async with limit:
            attempt = attempts.get(("seat", seat.name), 1)
            http_read_timeout = retry_timeout if number == first_round and retry_target == ("seat", seat.name) else None
            hosted = seat.engine == "darwin"
            hosted_managed = hosted and bool(seat.openrouter_quote)
            hosted_direct = (hosted and not hosted_managed and not memory and bool(retain_verified_reply)
                             and seat.engine_descriptor.get("recovery") == "phase_prefix")
            replay_phases = hosted_managed or hosted_direct
            pins = []
            memory_changed = False
            if memory:
                prior = recovered.start["body"] if recovered else previous_memory_starts.get(seat.name)
                if prior:
                    pins = prior["memory_selection"]
                if not recovered:
                    try:
                        brief, pins = await asyncio.to_thread(
                            memory.prepare, brief, question, pins if prior else None, sort_keys=sort_brief_keys,
                        )
                    except ValueError:
                        memory_changed = True
                brief_digest = prior["brief_sha256"] if prior and (recovered or memory_changed) else hashlib.sha256(
                    brief.encode(),
                ).hexdigest()
                if prior and brief_digest != prior["brief_sha256"]:
                    raise ValueError("The recorded Council seat memory brief changed.")

            def admit_memory(db):
                nonlocal memory_changed
                if live:
                    check_council_admission(db)
                private_call.require_current(db, writer.workspace)
                try:
                    memory.require_current(db, pins)
                except ValueError:
                    memory_changed = True
                    raise

            def admit_darwin(db):
                if live:
                    check_council_admission(db)
                if private_call:
                    private_call.require_current(db, writer.workspace)

            guard = await guard_for(
                number, attempt, seat=seat.name,
                admission_check=admit_memory if memory else admit_darwin if hosted else None,
                attempt_limit=seat.model_calls if hosted else None,
            )
            source_ids = source_packet["seats"][seat.name] if source_packet else []
            admitted = {key: source_packet["entries"][key] for key in source_ids} if source_packet else None
            role = roles.get(seat.name)
            can_assess = bool(answer_request and answer_request["seat"] == seat.name)
            retain_reply = bool(retain_verified_reply and guard and seat.destination_bindings()
                                and not (seat.openrouter_quote or hosted or memory))
            opening = {
                "round": number, "seat": seat.name, "requested": seat.target, "brief_sha256": brief_digest,
                **stored_council_opening(llm, seat, stored_policy),
                **({"http_read_timeout": http_read_timeout} if http_read_timeout is not None else {}),
                **({"read_timeout_override": True} if hold_read_timeouts and _supports_read_timeout_retry(llm, seat) else {}),
                **({"peer_ballots": peer_ballots} if peer_ballots is not None else {}),
                **({"voting_order_sequence": voting_order_sequence} if voting_order_sequence is not None else {}),
                **({"budget_owner": guard.owner} if guarded_stream or seat.openrouter_quote or hosted or retain_reply else {}),
                **({"engine": "darwin", "engine_sha256": contract_digest(seat.engine_descriptor)} if hosted else {}),
                **({"source_entries": source_ids} if source_packet else {}),
                **({"memory_selection": pins} if memory else {}),
                **({"prior_finding_refs": prior_finding_refs(seat_material[seat.name].get("previous_findings", ()))}
                   if record_consultation_findings else {}),
            }
            started = None
            if recovered:
                reply = recovered.for_start(opening, revision, attempt)
            else:
                started = await publish(f"start:{number}:{seat.name}", "seat.started", opening) if trace or writer else None
                if started is False:
                    return None
                stored_text = council_response_recorder(writer, started, seat, opening)
                if retain_reply and type(started) is int:
                    from wairu.sessions.council_text_recovery import retain_council_reply

                    retain_council_reply(guard, writer, started, seat.record(), retain_verified_reply,
                                         start_kind="seat.started", check=check_reply_authority,
                                         catalogs=catalog_identities if catalog_policy == VLLM_IDENTITY_POLICY else None)
                seat_system = system + "\n\n" + role["instructions"] if role else system
                trace_inputs = None
                if trace and trace.captures_council_inputs and type(started) is int and not (hosted and memory):
                    from wairu.sessions.trace_council_inputs import (
                        CODE_SEARCH_RANKS, VOTER_PRIOR_BALLOTS, blind_finding_basis, council_code_search_ranks,
                        council_input_basis, council_memory_brief_matches, voter_prior_ballot_basis,
                    )

                    try:
                        material = json.loads(brief) if memory or blind_swarm else None
                        if memory and not council_memory_brief_matches(material, pins):
                            raise ValueError("The private brief differs from the recorded memory selection")
                        findings = blind_finding_basis(material, blind_swarm) if blind_swarm else None
                        trace_inputs = council_input_basis(
                            started, role is not None, source_packet, seat.name, source_ids, findings=findings,
                        )
                        ranks = council_code_search_ranks(source_packet, seat.name, source_ids, trace_inputs["passages"])
                        if ranks:
                            trace_inputs[CODE_SEARCH_RANKS] = ranks
                        if (source_seal_sequence is not None and not linked_ballots
                                and (prior := seat_material[seat.name].get("previous_round"))):
                            trace_inputs[VOTER_PRIOR_BALLOTS] = voter_prior_ballot_basis(
                                started, source_seal_sequence, number, prior, ordinals,
                            )
                    except (AttributeError, KeyError, TypeError, ValueError):
                        pass  # Optional provenance leaves the admitted request unchanged.
                response_format = None
                if _structured_ballot_for(generation_policy, seat.name):
                    if consultation:
                        response_format = findings_response_format(
                            consultation, admitted, constrain_lines=generation_policy.get("constrain_finding_lines", False),
                            question=question if generation_policy.get("constrain_question_quotes") else None,
                        )
                    else:
                        line_entries = admitted if generation_policy.get("constrain_line_citations") else None
                        response_format = _ballot_response_format(
                            options, source_ids, with_requests=evidence_requests, can_assess=can_assess,
                            line_citations=line_citations, require_citations=require_citations, line_entries=line_entries,
                            require_quote_citation_array=generation_policy.get("require_quote_citation_array", False),
                            ballot_field_chars=ballot_field_chars,
                            ballot_max_citations=ballot_max_citations,
                            strict_numbered_ballots=generation_policy.get("strict_numbered_ballots", False),
                        )
                if memory_changed:
                    reply = {"requested": seat.target, "resolved": None, "usage": None, "status": "memory_changed"}
                else:
                    schedule = schedule_for(ordinals[seat.name])
                    if schedule is not None and type(started) is int:
                        schedule = replace(schedule, request_start_seq=started, track_dispatch=True)
                    phase_starts = {}
                    phase_returns = {}
                    original_phase_sequences = set()
                    phase_history, phase_retry = [], None
                    if replay_phases and previous:
                        from wairu.sessions.openrouter_recovery import council_phase_history

                        events = previous.eligible_events()
                        root = next((event for event in events if event["seq"] == started), None)
                        if root is not None:
                            phase_history, phase_retry = council_phase_history(events, root)
                            if hosted_direct:
                                original_phase_sequences = {row["seq"] for row in phase_history}
                                phase_returns = {
                                    (event["body"]["model_call"], event["body"].get("phase_attempt", 1)): event
                                    for event in events if event["kind"] == "seat.phase_returned"
                                    and event["body"]["started_seq"] == started
                                }

                    async def request(prompt, instructions, source, schema):
                        start_kind = "seat.phase_started" if hosted else "seat.started"
                        request_guard, request_schedule = guard, schedule
                        reply = None
                        if replay_phases:
                            phase = phase_starts[source]
                            owner, operation = phase["budget_owner"], phase["phase"]
                            phase_attempt = phase.get("phase_attempt", 1)
                            if hosted_managed:
                                from wairu.sessions.openrouter_recovery import recover_managed_council_phase

                                reply = await recover_managed_council_phase(
                                    llm, ledger, budget_id, owner, source, seat,
                                    min(seat_seconds, guard.accounting_wait_seconds),
                                )
                            elif source in original_phase_sequences:
                                from wairu.sessions.council_text_recovery import recover_direct_council_phase

                                try:
                                    reply = await asyncio.to_thread(
                                        recover_direct_council_phase, ledger, budget_id,
                                        {"seq": source, "body": phase}, seat.record(), seat.target, generation_policy or {},
                                        check=check_reply_authority,
                                    )
                                except ValueError as exc:
                                    raise AdviceReplayConflict(str(exc)) from exc
                                if reply and reply["status"] == "returned":
                                    reply["completion_recovered"] = True
                                elif (phase["model_call"], phase_attempt) in phase_returns:
                                    raise AdviceReplayConflict("The recorded Darwin outcome has no verified reply")
                            if reply is None:
                                def admit_phase(db):
                                    check_model_admission(db, prior=admit_memory if memory else admit_darwin)
                                    if ledger.has_owner_attempts(db, budget_id, owner):
                                        raise ValueError("This Darwin Council phase already has a spending attempt")

                                request_guard = await asyncio.to_thread(
                                    ledger.bind, budget_id, owner, output_limit=budget_limit, attempt_limit=1,
                                    check_admission=admit_phase,
                                )
                                if hosted_direct:
                                    from wairu.sessions.council_text_recovery import retain_council_reply

                                    retain_council_reply(
                                        request_guard, writer, source, seat.record(), retain_verified_reply,
                                        start_kind=start_kind, check=check_reply_authority,
                                    )
                                if schedule is not None:
                                    request_schedule = replace(schedule, request_start_seq=source)
                        if reply is None:
                            reply = await _ask(
                                llm, seat, prompt, instructions, seat_seconds, request_guard,
                                trace=trace if not memory or trace_inputs is not None else None,
                                guarded_stream=guarded_stream, output_limit=output_limit or _LEGACY_OUTPUT_TOKENS,
                                generation_policy=generation_policy, schedule=request_schedule,
                                trace_inputs=None if hosted else trace_inputs,
                                trace_memory_count=len(pins) if memory and trace_inputs is not None else None,
                                provider_capture=(record_provider_outcomes(
                                    writer, number - 1, source, start_kind=start_kind,
                                ) if writer else None),
                                started_at=source if writer else None, response_format=schema,
                                http_read_timeout=http_read_timeout,
                                stored_text=stored_text,
                                trace_scope={"participant": "seat", "round": number, "brief_revision": revision,
                                             "attempt": attempt, "seat": ordinals[seat.name],
                                             **({"phase_sequence": source} if hosted else {})},
                            )
                            if hosted_managed and (reply["status"] in {"budget_unconfirmed", BUDGET_ADMISSION_BUSY} or (
                                reply["status"] == "returned" and not request_guard.openrouter_completion_staged
                            )):
                                reply = {**reply, "status": "reply_unconfirmed"}
                        if hosted_direct and reply["status"] in {"budget_unconfirmed", BUDGET_ADMISSION_BUSY}:
                            reply = {**reply, "status": "reply_unconfirmed"}
                        if hosted_direct and workflow_owned and await park_budget(started, request_guard, reply):
                            reply = {**reply, "status": "reply_unconfirmed"}
                        if replay_phases:
                            if phase_attempt > 1:
                                reply = {**reply, "phase_attempt": phase_attempt}
                            if operation != "council.ballot" and reply.get("finish_reason") == "length":
                                return {**reply, "status": "phase_output_limit"}
                        return reply

                    async def phase_event(kind, body):
                        command = f"phase:{number}:{seat.name}:{body['model_call']}:{kind}"
                        if replay_phases:
                            from wairu.sessions.openrouter_recovery import council_phase_owner

                            ordinal = body["model_call"]
                            prior = phase_history[ordinal - 1]["body"] if ordinal <= len(phase_history) else {}
                            if prior and any(body[key] != prior[key] for key in ("phase", "input_sha256")):
                                raise AdviceReplayConflict("The Darwin phase input changed before replay")
                            selected = prior
                            if phase_retry and phase_retry["body"]["model_call"] == ordinal:
                                selected = phase_retry["body"]
                            phase_attempt = selected.get("phase_attempt", 1)
                            owner = council_phase_owner(guard.owner, ordinal, phase_attempt)
                            body = {**body, "budget_owner": owner}
                            if phase_attempt > 1:
                                body.update(phase_attempt=phase_attempt, retry_of=selected["retry_of"])
                                command += f":phase-attempt-{phase_attempt}"
                            if kind == "returned" and (recorded := phase_returns.get((ordinal, phase_attempt))):
                                saved = recorded["body"]
                                if any(body.get(key) != saved.get(key) for key in ("status", "resolved", "input_sha256")):
                                    raise AdviceReplayConflict("The recovered Darwin phase disagrees with the original outcome")
                                return recorded["seq"]
                        source = await publish(
                            command, f"seat.phase_{kind}",
                            {**body, "round": number, "seat": seat.name, "started_seq": started},
                        )
                        if replay_phases and kind == "started" and type(source) is int:
                            phase_starts[source] = body
                        return source

                    if hosted:
                        advice_reserve = None
                        if not hosted_managed and (generation_policy or {}).get("fit_darwin_advice"):
                            generation = _request_generation(
                                llm, seat, output_limit or _LEGACY_OUTPUT_TOKENS, generation_policy, guard,
                            )
                            advice_reserve = generation["max_output_tokens"]
                            if generation_policy.get("output_budget_fit") == "answer_first":
                                advice_reserve = generation.get("answer_token_allowance", advice_reserve)
                        reply = await darwin_ballot(
                            llm, seat, question, brief, seat_system, seat_seconds, guard, request, phase_event,
                            response_format, advice_reserve=advice_reserve, direct_replay=hosted_direct,
                            prior_ballot=next((row["body"] for row in phase_history
                                               if row["body"]["phase"] == "council.ballot"), None) if hosted_direct else None,
                        )
                    else:
                        reply = await request(brief, seat_system, started, response_format)
                if memory_changed:
                    reply = {**reply, "status": "memory_changed"}
                elif memory and reply["status"] == "returned" and not guard.admissions and not hosted_managed:
                    reply = {k: v for k, v in reply.items() if k != "response"} | {"status": "memory_unconfirmed"}
            if reply["status"] in {"accounting_pending", "verified_reply_pending", "reply_unconfirmed"}:
                return None
            if workflow_owned and reply["status"] in {"budget_unconfirmed", BUDGET_ADMISSION_BUSY}:
                return None
            if workflow_owned and not hosted_direct and await park_budget(started, guard, reply):
                return None
            if (hold_read_timeouts and reply["status"] in {"failed", "timed_out"}
                    and (reply.get("provider_diagnostics") or {}).get("failure") == READ_TRANSPORT_TIMEOUT):
                return None
            if not recovered and catalog_policy == VLLM_IDENTITY_POLICY:
                attach_vllm_identity(reply, seat, catalog_identities)
            if consultation:
                repair_trailing_brace = (consultation.get("repair_finding_brace", bool(consultation.get("prompt_finding_words")))
                                         and not _structured_ballot_for(generation_policy, seat.name))
                record = {"seat": seat.name, **_record_findings(
                    reply, consultation, question, admitted, repair_trailing_brace=repair_trailing_brace,
                )}
            else:
                record = {"seat": seat.name, **_vote(
                    reply, options, admitted, with_requests=evidence_requests,
                    can_assess=can_assess,
                    require_citations=require_citations,
                    correct_citation_offsets=citation_offset_policy == CITATION_OFFSET_POLICY,
                    line_citations=line_citations,
                    deduplicate_citations=(generation_policy or {}).get("deduplicate_citations", False),
                    correct_citation_entries=(generation_policy or {}).get("correct_citation_entries", False),
                    ballot_field_chars=ballot_field_chars,
                    ballot_max_citations=ballot_max_citations,
                    required_rationale=required_rationale.get(seat.name, ()),
                )}
            if worktree_review and record["status"] == "voted":
                record["worktree_delivery"] = {
                    "evidence_sha256": evidence["sha256"], "brief_sha256": brief_digest,
                }
                if focus := focused_views.get(seat.name, {}).get("focus"):
                    record["worktree_delivery"]["focused_paths"] = focus["included_paths"]
            if role:
                record.update(role_id=role["id"], role_sha256=role["sha256"], system_sha256=role["system_sha256"])
            for key in ("previous_citation_feedback", "previous_output_feedback"):
                if feedback := seat_material[seat.name].get(key):
                    record[key] = feedback
            if ballot_retry and seat.name in ballot_retry.get("feedback", {}):
                record["feedback_source"] = {"council_id": ballot_retry["parent"], "seal_seq": ballot_retry["seal_seq"]}
            if memory:
                record["findings_audience"] = "owner"
                record["memory_admitted"] = pins if recovered or guard.admissions or (
                    hosted_managed and any("managed_charge" in phase for phase in reply.get("engine_phases", []))
                ) else []
            if source_packet:
                record["source_delivery"] = {
                    "status": "returned"
                    if "response" in reply
                    else ("denied" if reply["status"] == "budget_denied" else "unconfirmed"),
                    "entries": source_ids if "response" in reply else [],
                    "packet_sha256": source_packet["sha256"],
                    "brief_sha256": brief_digest,
                }
                if "response" in reply:
                    record["source_delivery"].update(
                        granted_references(source_packet, admitted.values())
                    )
                    for key in ("worker_reads", "search_hits", "code_receipts"):
                        if origins := source_packet.get(key, {}).get(seat.name):
                            record["source_delivery"][key] = origins
                    if linked_ballots:
                        record["withdrawn_finding_basis"] = seat_material[seat.name].get("findings_with_withdrawn_sources", [])
            if owner_review:
                record["attempt"] = attempt
            if writer or trace:
                sequence = await publish(
                    f"{number}:{seat.name}",
                    "seat.returned",
                    {"round": number, "record": record},
                )
                if latest and type(sequence) is int:
                    return_sequences[seat.name] = sequence
            return record

    seats_by_name = {seat.name: seat for seat in seats}
    prior_ballot_bytes = (generation_policy or {}).get("prior_ballot_field_bytes", 0)
    peer_ballot_bytes = (generation_policy or {}).get("peer_ballot_field_bytes", 0)
    facilitator_ballot_bytes = (generation_policy or {}).get("facilitator_ballot_field_bytes", 0)
    shared_ballot_budget = (generation_policy or {}).get("shared_ballot_budget_bytes", 0)
    # A new admission records audience limits even when they're disabled.
    seat_brief_projection = bool(
        {"peer_ballot_field_bytes", "facilitator_ballot_field_bytes", "shared_ballot_budget_bytes"}
        & (generation_policy or {}).keys()
    )

    def render_seat_brief(value):
        return json.dumps(_limit_ballot_context(value, shared_ballot_budget), ensure_ascii=False, sort_keys=sort_brief_keys)

    include_prior_tally = (generation_policy or {}).get("include_prior_ballot_tally", False)
    include_citation_feedback = (generation_policy or {}).get("include_prior_citation_feedback", False)
    include_output_feedback = (generation_policy or {}).get("include_prior_output_feedback", False)
    output_feedback_version = (generation_policy or {}).get("output_feedback_version")
    ballot_length_guidance = []
    if not consultation:
        if ballot_field_chars:
            ballot_length_guidance.append(
                f"Keep each of rationale, strongest_objection and verification within {ballot_field_chars} characters."
            )
        if ballot_max_citations and source_packet:
            ballot_length_guidance.append(f"Include at most {ballot_max_citations} source citations.")
    for number in range(first_round, rounds + 1):
        current_seats = active_seats(decision_method, number, seats)
        if decision_method:
            material["decision_stage"] = decision_stage(decision_method, number)
        brief = json.dumps(material, ensure_ascii=False, sort_keys=sort_brief_keys)
        seat_material = {}
        previous_by_seat = {record["seat"]: record for record in previous_records}
        for seat in current_seats:
            scoped = blind_material(material, blind_swarm, f"seat/{seat.name}")
            if ballot_retry and (feedback := ballot_retry.get("feedback", {}).get(seat.name)):
                scoped = {**scoped, **feedback}
            previous_ballot = previous_by_seat.get(seat.name)
            if (include_output_feedback and not consultation and previous_ballot
                    and (feedback := _previous_output_feedback(
                        previous_ballot, number - 1, version=output_feedback_version,
                        ballot_field_chars=ballot_field_chars, ballot_max_citations=ballot_max_citations,
                    ))):
                scoped = {**scoped, "previous_output_feedback": feedback}
            if (consultation and consultation.get("prompt_finding_words")
                    and not _structured_ballot_for(generation_policy, seat.name)):
                scoped = {**scoped, "finding_reply_format": prompt_finding_format(consultation)}
            if ballot_length_guidance:
                scoped = {**scoped, "ballot_length_instruction": " ".join(ballot_length_guidance)}
            if focused_views:
                scoped = {**scoped, "review_evidence": focused_views[seat.name]}
            if source_packet:
                allowed = source_packet["seats"][seat.name]
                scoped = scoped_material(scoped, source_packet, allowed, line_citations=line_citations or bool(consultation))
                if required := required_rationale.get(seat.name):
                    scoped["required_rationale"] = required
                    scoped["required_rationale_instruction"] = (
                        "For a non-null choice, provide a verified citation with field rationale for "
                        "every listed entry_id. Cite each required passage separately."
                    )
                if include_citation_feedback and previous_ballot:
                    feedback = _previous_citation_feedback(
                        previous_ballot, source_packet, number - 1, line_citations=line_citations,
                        version=generation_policy.get("citation_feedback_version"),
                    )
                    if feedback:
                        scoped["previous_citation_feedback"] = feedback
                if consultation and previous_consultation_records:
                    if retain_consultation_citations:
                        scoped["previous_findings"] = scoped_prior_findings(
                            previous_consultation_records, retained_consultation_findings, previous_consultation_round,
                            consultation, source_packet["seats"], allowed,
                        )
                    else:
                        permitted = set(allowed)
                        visible = [row for row in previous_consultation_records
                                   if permitted.issuperset(source_packet["seats"][row["seat"]])]
                        scoped["previous_findings"] = bounded_findings(visible, consultation, redact=False)
                if blind_origins:
                    links = finding_source_links(blind_origins, source_packet, (seat.name,), allowed)
                    if links:
                        scoped["finding_sources"] = links
                    if checks := checked_links(
                        blind_origins, source_packet, (seat.name,), allowed,
                        numbered=line_citations and blind_protocol in NUMBERED_CHECKED_PROTOCOLS,
                    ):
                        scoped["checked_findings"] = checks
                    if prior_source_packet:
                        prior = finding_source_links(blind_origins, prior_source_packet, (seat.name,),
                                                     prior_source_packet["seats"][seat.name])
                        affected = [finding for finding, entries in prior.items() if any(
                            source_refresh["mapping"].get(entry) not in links.get(finding, ()) for entry in entries
                        )]
                        if blind_protocol in CHECKED_BLIND_BALLOTS_PROTOCOLS:
                            current_checks = {checked_link_key(row) for row in scoped.get("checked_findings", ())}
                            for row in checked_links(blind_origins, prior_source_packet, (seat.name,),
                                                     prior_source_packet["seats"][seat.name]):
                                successor = source_refresh["mapping"].get(row["entry_id"])
                                if checked_link_key({**row, "entry_id": successor}) not in current_checks:
                                    affected.append(row["finding_id"])
                        if affected:
                            scoped["findings_with_withdrawn_sources"] = list(dict.fromkeys(affected))
                if linked_ballots and previous_records:
                    scoped["previous_round"] = scoped_linked_ballots(
                        previous_records, blind_origins, allowed, scoped, legacy_refresh=legacy_refresh,
                    )
            if (prior_ballot_bytes or include_prior_tally) and (visible_prior := scoped.get("previous_round")):
                scoped = dict(scoped)
                if include_prior_tally:
                    scoped["visible_prior_round_tally"] = _visible_ballot_tally(visible_prior)
                if prior_ballot_bytes:
                    scoped["previous_round"] = _excerpt_ballots(visible_prior, prior_ballot_bytes)
            seat_material[seat.name] = scoped
        if answer_request:
            name = answer_request["seat"]
            seat_material[name] = {**seat_material[name], "evidence_request": {
                key: answer_request[key] for key in ("id", "kind", "need", "why")
            }}
        if source_refresh:
            for name, value in seat_material.items():
                value["removed_source_outcomes"] = source_refresh["removed"][name]
        briefs = {
            name: render_seat_brief(value)
            if seat_brief_projection or source_packet or blind_swarm is not None or prior_ballot_bytes or include_prior_tally
            else brief
            for name, value in seat_material.items()
        }
        agenda = None
        agenda_sequence = prior_agenda_sequence
        voting_order = _voting_order(ordinals, "source_refresh" if source_refresh else "opening_round") if choose_order else None
        if number > 1 and facilitator and not source_refresh:
            recovered_agenda = previous.recovered.get(("facilitator", None)) if previous and number == first_round else None
            if (lookup_only or (retry_target is not None and retry_target[0] != "facilitator")) and (
                prior_agenda is None and recovered_agenda is None
            ):
                return (await asyncio.to_thread(CouncilReview.read, writer)).inspect()
            moderator_attempt = attempts.get(("facilitator", None), 1)
            moderator_material = blind_material(material, blind_swarm, "facilitator")
            if source_packet:
                grants = source_packet["seats"]
                common = [
                    key
                    for key in grants[seats[0].name]
                    if all(key in allowed for allowed in grants.values())
                ]
                moderator_material = scoped_material(moderator_material, source_packet, common)
                if blind_origins and (links := finding_source_links(blind_origins, source_packet, tuple(grants), common)):
                    moderator_material["finding_sources"] = links
                if blind_origins and (checks := checked_links(blind_origins, source_packet, tuple(grants), common)):
                    moderator_material["checked_findings"] = checks
                if linked_ballots:
                    moderator_material["previous_round"] = scoped_linked_ballots(
                        previous_records, blind_origins, common, moderator_material, legacy_refresh=legacy_refresh,
                    )
            moderator_prior = moderator_material["previous_round"]
            projected = _facilitator_material(
                moderator_material, number - 1, facilitator_ballot_bytes, shared_ballot_budget,
            )
            if (linked_ballots or facilitator_ballot_bytes or shared_ballot_budget or workflow_owned
                    ) and (prior_agenda or prior_facilitator_start):
                recorded = prior_agenda or prior_facilitator_start
                moderator_brief = json.dumps(projected, ensure_ascii=False, sort_keys=sort_brief_keys)
                if recorded["brief_sha256"] != hashlib.sha256(moderator_brief.encode()).hexdigest():
                    raise ValueError("The recorded facilitator brief no longer matches the council's evidence grants")
            agenda = prior_agenda or await _facilitate(
                llm,
                facilitator,
                moderator_prior,
                projected,
                facilitator_system,
                number,
                seat_seconds,
                await guard_for(number, moderator_attempt),
                publish,
                sort_brief_keys=sort_brief_keys,
                output_limit=output_limit or _LEGACY_OUTPUT_TOKENS, generation_policy=generation_policy,
                ordinals=ordinals,
                source_seal_sequence=source_seal_sequence,
                choose_order=choose_order,
                trace=trace,
                revision=revision,
                attempt=moderator_attempt,
                guarded_stream=guarded_stream,
                schedule=schedule_for(len(seats) + 1),
                writer=writer,
                blind_swarm=blind_swarm,
                recovered=recovered_agenda,
                verified_reply_limit=retain_verified_reply,
                check_reply_authority=check_reply_authority,
                workflow_owned=workflow_owned,
                park_budget=park_budget if workflow_owned else None,
                stored_policy=stored_policy,
            )
            if agenda is None:
                return (await asyncio.to_thread(CouncilReview.read, writer)).inspect()
            if sort_brief_keys:
                agenda["brief_revision"] = revision
            elif prior_agenda is not None:
                agenda = {k: v for k, v in prior_agenda.items() if k != "brief_revision"}
                if agenda["status"] == "published":
                    agenda["challenges"] = _facilitator_plan(
                        agenda["response"], moderator_prior, projected["previous_round"], number,
                        choose_order=choose_order,
                    )["challenges"]
            if choose_order:
                if prior_agenda is not None:
                    checked_order = (
                        _facilitator_plan(agenda["response"], moderator_prior,
                                          projected["previous_round"], number, choose_order=True)["voting_order"]
                        if agenda["status"] in ("published", "invalid_challenges")
                        else _voting_order(ordinals, agenda["status"])
                    )
                    if agenda.get("voting_order") != checked_order:
                        raise ValueError("The recorded facilitator order changed")
                voting_order = agenda["voting_order"]
            if owner_review:
                agenda["attempt"] = moderator_attempt
            if prior_agenda is None and (writer or trace):
                published = await publish(f"facilitator-{number}", "facilitator.returned", agenda)
                agenda_sequence = published if type(published) is int else None
            if pause_seq is not None:
                return (await asyncio.to_thread(CouncilReview.read, writer)).inspect()
            if decision_method == "facilitated" and agenda["status"] != "published":
                current_seats = []
            for challenge in agenda["challenges"]:
                target = challenge["target"]
                seat_material[target] = {**seat_material[target], "facilitator_question": challenge}
                briefs[target] = render_seat_brief(seat_material[target])
        if ordered:
            outcomes = {}
            earlier = []
            sequence = voting_order["seats"] if voting_order else [seat.name for seat in current_seats]
            for name in sequence:
                seat = seats_by_name[name]
                peer_ballots = None
                if latest and name in review_seats:
                    visible = ballot_projection(earlier)
                    if linked_ballots:
                        visible = scoped_linked_ballots(
                            earlier, blind_origins, source_packet["seats"][name], seat_material[name],
                            legacy_refresh=legacy_refresh,
                        )
                    elif source_packet:
                        visible = scoped_ballots(visible, source_packet, source_packet["seats"][name])
                    if peer_ballot_bytes:
                        visible = _excerpt_ballots(visible, peer_ballot_bytes)
                    briefs[name] = render_seat_brief({**seat_material[name], "earlier_ballots": visible})
                    if writer:
                        peer_ballots = [
                            {"seat": row["seat"], "return_sequence": return_sequences[row["seat"]],
                             "state": "included" if row["ballot"] else
                             "withheld" if row["status"] == "withheld" else "no_ballot"}
                            for row in visible
                        ]
                record = await consult(seat, briefs[name], number, peer_ballots, agenda_sequence if choose_order else None)
                if record is None:
                    return (await asyncio.to_thread(CouncilReview.read, writer)).inspect()
                outcomes[name] = record
                if pause_seq is not None:
                    break
                if latest and name in review_seats:
                    earlier.append(record)
            records = list(outcomes.values()) if pause_seq is not None else [outcomes[seat.name] for seat in current_seats]
        else:
            if linked_ballots:
                for name, value in briefs.items():
                    check_voter_brief(name, hashlib.sha256(value.encode()).hexdigest())
            try:
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(consult(seat, briefs[seat.name], number)) for seat in seats]
            except* (CouncilChargeChanged, AdviceReplayConflict) as errors:
                raise errors.exceptions[0] from None
            records = [task.result() for task in tasks]
        if lookup_only or pause_seq is not None or any(record is None for record in records):
            return (await asyncio.to_thread(CouncilReview.read, writer)).inspect()
        decision = (consultation_round(question, consultation, records) if consultation else
                    summarize_round(question, options, current_seats, records, quorum=quorum))
        if ordered:
            decision["order"] = order
        if voting_order:
            decision["voting_order"] = voting_order
        decision["publication"] = "independent" if number == 1 else "previous-round"
        if latest:
            decision.update(knowledge=knowledge, publication="latest")
        if source_refresh:
            decision["publication"] = "source-refresh"
            decision["source_refresh"] = {
                "comparison_sha256": intent["comparison"],
                "review_seats": source_refresh["review_seats"],
            }
        seal = {"round": number, "brief_sha256": hashlib.sha256(brief.encode()).hexdigest()}
        if agenda:
            decision["facilitation"] = agenda
        if decision_method:
            record_method_outcome(decision, decision_method, number, agenda)
        elif (number < rounds and not pause_between_rounds
              and (generation_policy or {}).get("stop_on_transport_failure")
              and all_seat_connections_failed(records)):
            decision["stop_reason"] = TRANSPORT_FAILURE_STOP
        if agenda or source_packet or latest or blind_swarm is not None or focused_views:
            decision["seat_brief_sha256"] = {
                name: hashlib.sha256(value.encode()).hexdigest()
                for name, value in briefs.items()
                if name in review_seats
            }
            seal["seat_brief_sha256"] = decision["seat_brief_sha256"]
        if source_packet:
            mixed = mixed_sources(source_packet)
            if mixed:
                decision["mixed_sources"] = True
            index = source_packet.get("index")
            if index and (
                not mixed
                or any(source_origin(row) == "index" for row in source_packet["entries"].values())
            ):
                decision["source_index"] = index
            decision["source_commit"] = source_packet["commit"]
            if source_packet["schema"] == GIT_REVISIONS_SCHEMA:
                decision["source_commits"] = passage_commits(source_packet["entries"].values())
            if source_packet["schema"] == WORKSPACE_SCHEMA:
                decision["source_workspace"] = True
            if research_protocol(source_packet) is not None:
                decision["research_sources"] = True
                if source_packet.get("research"):
                    decision["mixed_research_sources"] = True
            decision["source_packet_sha256"] = source_packet["sha256"]
        if require_citations:
            decision["citation_policy"] = citation_policy
        if owner_review:
            decision["brief_revision"] = revision
            if intent:
                decision["owner_decision"] = intent
            if stable_rounds:
                stability_history.append(decision)
                if number < rounds and not decision.get("stop_reason"):
                    if proof := stable_round_evidence(stability_history, stable_rounds):
                        decision.update(stop_reason=STABLE_ROUND_STOP, round_stability=proof)
            seal["decision"] = decision
            if budget_id:
                seal.update(await asyncio.to_thread(council_budget_snapshot, ledger, budget_id, council_id))
            if workflow_owned and ranked_dispatch_refused(decision):
                decision["stop_reason"] = RANKED_SEARCH_REVOKED
        if writer or trace:
            accepted = await publish(
                f"seal-{number}",
                "round.sealed",
                seal,
            )
            if not accepted:
                return (await asyncio.to_thread(CouncilReview.read, writer)).inspect()
            source_seal_sequence = accepted if type(accepted) is int else None
        if owner_review:
            recorded = await asyncio.to_thread(CouncilReview.read, writer)
            if terminal_seal(seal, rounds):
                memo = recorded.report(recorded.seals, awaiting=False)
                await publish("memo", "council.closed", memo)
                return memo
            if pause_between_rounds:
                return recorded.report(recorded.seals, awaiting=True)
            if retry_target is not None or stop_after_current_round:
                return recorded.inspect()
            material["previous_round_context"] = {"question": question, "brief_revision": revision}
            returned.clear()
            return_sequences.clear()
            previous_starts.clear()
            previous_memory_starts.clear()
            carried.clear()
            attempts.clear()
            prior_agenda = None
            prior_facilitator_start = None
            prior_agenda_sequence = None
        history.append(decision)
        if decision.get("stop_reason") == TRANSPORT_FAILURE_STOP:
            break
        previous_records = records
        share_prior(previous_records, number)
    report = dict(history[-1])
    if roles:
        report.update(voter_roles=roles, ballot_instructions=system)
    if preview is not None:
        report["roster_preview"] = preview
    if generation_policy:
        report["generation_policy"] = generation_policy
    if max_parallel != LEGACY_COUNCIL_PARALLEL:
        report["max_parallel"] = max_parallel
    if guarded_stream:
        report["transport"] = transport
    if preset is not None:
        report["preset"] = preset
    if preset_sources is not None:
        report["preset_sources"] = preset_sources
    if len(history) > 1:
        report["rounds"] = history
    if budget_id:
        report.update(await asyncio.to_thread(council_budget_snapshot, ledger, budget_id, council_id))
        report["council_id"] = council_id
    if evidence:
        report["review_evidence"] = evidence
    if writer or trace:
        report["council_id"] = council_id
        await publish("memo", "council.closed", report)
    return report


def ballot_projection(records: list[dict]) -> list[dict]:
    return [{"seat": r["seat"], "status": r["status"], "ballot": r.get("ballot")} for r in records]


def _visible_ballot_tally(ballots: list[dict]) -> dict:
    votes = Counter(row["ballot"]["choice"] for row in ballots if row["status"] == "voted")
    non_votes = Counter(row["status"] for row in ballots if row["status"] != "voted")
    return {"votes": dict(votes), "non_votes": dict(non_votes)}


def _ballot_prefix(text: str, field_bytes: int) -> tuple[str, int]:
    raw = text.encode("utf-8")
    if len(raw) <= field_bytes:
        return text, 0
    prefix = raw[:field_bytes].decode("utf-8", errors="ignore")
    return prefix, len(raw) - len(prefix.encode("utf-8"))


def _excerpt_ballots(ballots: list[dict], field_bytes: int) -> list[dict]:
    """Limit visible narrative fields while preserving seat, choice and scope."""
    projected = []
    for row in ballots:
        if (ballot := row.get("ballot")) is None:
            projected.append(row)
            continue
        excerpts = {}
        omitted = dict(row.get("omitted_narrative_bytes", {}))
        for field in _BALLOT_EXPLANATIONS:
            text, remaining = _ballot_prefix(ballot[field], field_bytes)
            if remaining:
                excerpts[field] = text
                omitted[field] = omitted.get(field, 0) + remaining
        if excerpts:
            row = {**row, "ballot": {**ballot, **excerpts}, "omitted_narrative_bytes": omitted}
        projected.append(row)
    return projected


def _limit_ballot_context(brief: dict, budget: int) -> dict:
    """Share one byte allowance evenly across visible explanations in this brief."""
    if not budget:
        return brief
    rosters = {key: brief[key] for key in ("previous_round", "earlier_ballots") if key in brief}
    lengths = sorted(
        len(ballot[field].encode("utf-8"))
        for rows in rosters.values()
        for row in rows
        if (ballot := row.get("ballot")) is not None
        for field in _BALLOT_EXPLANATIONS
    )
    for index, length in enumerate(lengths):
        share = budget // (len(lengths) - index)
        if length > share:
            return {**brief, **{key: _excerpt_ballots(rows, share) for key, rows in rosters.items()}}
        budget -= length
    return brief


def summarize_round(
    question: str, options: list[str], seats: list[Seat], records: list[dict], *, quorum: dict | None = None,
) -> dict:
    votes = Counter(r["ballot"]["choice"] for r in records if r["status"] == "voted")
    recommendation = None
    support = {}
    pooled = any(seat.pool_name for seat in seats)
    minimum = quorum["minimum_votes"] if quorum else len(seats) // 2 + 1
    required = quorum["required_seats"] if quorum else []
    min_routes, min_models = quorum_diversity(quorum)
    for option in options:
        agreeing = [
            r for r in records if r["status"] == "voted" and r["ballot"]["choice"] == option
        ]
        gate = voting_support(agreeing, minimum, required, quorum=quorum)
        support[option] = {
            "distinct_routes": gate["distinct_routes"],
            "distinct_model_identities": gate["distinct_model_identities"],
            "route_only_seats": [r["seat"] for r in agreeing if not r.get("reported_model")],
        }
        unverified = [row["seat"] for row in agreeing if VLLM_IDENTITY in row and not row[VLLM_IDENTITY]]
        if unverified:
            support[option]["unverified_model_identity_seats"] = unverified
        if quorum:
            support[option].update(votes_short=max(0, minimum - votes[option]),
                                   missing_required_seats=gate["missing_required_seats"])
        diverse = gate["distinct_routes"] >= min_routes and gate["distinct_model_identities"] >= min_models
        if (pooled or quorum or any(VLLM_IDENTITY in row for row in agreeing)) and votes[option] >= minimum and not diverse:
            support[option]["diversity_shortfall"] = True
        if not gate["failed_checks"]:
            recommendation = option
    return {
        "schema": "wairu.council.round.v1",
        "question": question,
        "options": options,
        "publication": "independent",
        "seats": records,
        "votes": {k: votes[k] for k in options},
        "support": support,
        **({"quorum": quorum} if quorum else {}),
        "recommendation": recommendation,
        "status": "advisory" if recommendation is not None else "unresolved",
    }
