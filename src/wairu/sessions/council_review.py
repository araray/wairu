"""Project sealed owner-review boundaries and fence commands against a private council."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from wairu.sessions.council_blind import (
    BLIND_SWARM_PROTOCOLS,
    CHECKED_BLIND_BALLOTS_PROTOCOLS,
    CHECKED_RESULT_VALUES_PROTOCOL,
    LINKED_BLIND_SWARM_PROTOCOLS,
    finding_origins,
    passage_protocol,
    validate_blind_swarm,
)
from wairu.sessions.council_catalog import VLLM_IDENTITY_POLICY
from wairu.sessions.council_consultation import (
    CONSULTATION_SCHEMA, consultation_round, prior_finding_refs, require_consultation_packet, retain_verified_findings,
    scoped_prior_findings, valid_consultation, validate_findings,
)
from wairu.sessions.council_decision import (
    READ_TRANSPORT_TIMEOUT,
    STABLE_ROUND_STOP,
    TRANSPORT_FAILURE_STOP,
    active_seats,
    all_seat_connections_failed,
    council_quorum,
    method_calls,
    method_failure,
    method_rounds,
    stable_round_evidence,
    terminal_seal,
)
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.council_evidence_requests import REQUEST_PROTOCOL, sealed_requests
from wairu.sessions.council_findings import has_checked_grants, has_checked_values, validate_checked_grants
from wairu.sessions.council_research import MIXED_RESEARCH_PROTOCOL, RESEARCH_PROTOCOL
from wairu.sessions.council_sources import (
    CITATION_OFFSET_POLICY, GIT_REVISIONS_PROTOCOL, RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY,
    WORKSPACE_SOURCE_PROTOCOL, packet_at, remap_required_rationale, require_citation_sources,
    verify_quote_citation_bindings, verify_rationale_citations,
)
from wairu.sessions.council_usage import council_owner_prefix
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest
from wairu.sessions.swarm_scheduling import queued_requests_before_dispatch_in

if TYPE_CHECKING:
    from wairu.sessions.openrouter_recovery import RecoveredCouncilReply


def owner_decision(
    action: str,
    seal: int,
    revision: int,
    operation: str | None,
    question: str | None,
    reason: str | None,
    *,
    comparison: str | None = None,
    against: str | None = None,
    against_index: str | None = None,
    allow_source: list[str] | None = None,
    replace: list[str] | None = None,
) -> dict:
    if action not in {"pass", "redirect", "end", "refresh"}:
        raise ValueError("Choose pass, redirect, refresh or end")
    if seal < 1 or revision < 1:
        raise ValueError("Review needs a positive seal cursor and brief revision")
    if action == "redirect":
        if not question or not question.strip() or not reason or not reason.strip():
            raise ValueError("Redirect requires a new question and a reason")
    elif question is not None or reason is not None:
        raise ValueError("A new question and reason belong to a redirect")
    intent = {"action": action, "seal_seq": seal, "brief_revision": revision}
    if action == "redirect":
        intent.update(question=question.strip(), reason=reason.strip())
    if action == "refresh":
        if comparison is None or not re.fullmatch(r"[0-9a-f]{64}", comparison):
            raise ValueError("Refresh requires --comparison with the digest from council sources")
        intent.update(
            comparison=comparison,
            against=against or "HEAD",
            allowed_sources=sorted(set(allow_source or [])),
            replacements=sorted(replace or []),
        )
        if against_index is not None:
            intent["against_index"] = against_index
    elif comparison is not None or against is not None or against_index is not None or allow_source or replace:
        raise ValueError("Source comparison options belong to a refresh")
    return _operation(intent, operation)


def _operation(intent: dict, operation: str | None) -> dict:
    if operation is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", operation):
        raise ValueError(
            "Choose an operation ID of at most 128 letters, digits, dots, dashes or underscores"
        )
    return {**intent, "operation": operation if operation is not None else contract_digest(intent)}


LIVE_VERSION = 10
SCHEDULED_STREAM_VERSION = 12
SCHEDULED_STREAM_TRANSPORT = "guarded-text-stream-v2"
POOLED_STREAM_VERSION = 13
POOLED_STREAM_TRANSPORT = "guarded-pool-stream-v1"
PROFILED_WORKTREE_VERSION = 14
PROFILED_POOL_WORKTREE_VERSION = 15
WORKFLOW_COUNCIL_VERSION = 16
WORKFLOW_POOL_COUNCIL_VERSION = 17
ORDERED_VERSION = 18
LATEST_KNOWLEDGE_VERSION = 19
FACILITATOR_ORDER_VERSION = 20
FINDING_COUNCIL_VERSION = 21
FINDING_POOL_COUNCIL_VERSION = 22
QUORUM_COUNCIL_VERSION = 23
MANAGED_OPENROUTER_VERSION = 24
MANAGED_OPENROUTER_STREAM_VERSION = 25
CITATION_COUNCIL_VERSION = 26
CITATION_COVERAGE_VERSION = 27
BALLOT_RETRY_VERSION = 28
MANAGED_OPENROUTER_STREAM_TRANSPORT = "guarded-managed-openrouter-stream-v1"
_MANAGED_OPENROUTER_VERSIONS = {MANAGED_OPENROUTER_VERSION, MANAGED_OPENROUTER_STREAM_VERSION}
_FINDING_VERSIONS = {FINDING_COUNCIL_VERSION, FINDING_POOL_COUNCIL_VERSION}
_STREAM_TRANSPORTS = {
    11: "guarded-text-stream-v1", SCHEDULED_STREAM_VERSION: SCHEDULED_STREAM_TRANSPORT,
    POOLED_STREAM_VERSION: POOLED_STREAM_TRANSPORT,
    PROFILED_WORKTREE_VERSION: SCHEDULED_STREAM_TRANSPORT,
    PROFILED_POOL_WORKTREE_VERSION: POOLED_STREAM_TRANSPORT,
    WORKFLOW_COUNCIL_VERSION: SCHEDULED_STREAM_TRANSPORT,
    WORKFLOW_POOL_COUNCIL_VERSION: POOLED_STREAM_TRANSPORT,
    FINDING_COUNCIL_VERSION: SCHEDULED_STREAM_TRANSPORT,
    FINDING_POOL_COUNCIL_VERSION: POOLED_STREAM_TRANSPORT,
    MANAGED_OPENROUTER_STREAM_VERSION: MANAGED_OPENROUTER_STREAM_TRANSPORT,
}
OWNER_VERSIONS = frozenset(range(3, BALLOT_RETRY_VERSION + 1))
QUEUE_RECOVERY = "owner.queue_recovered"
REQUEST_BUDGET_WAIT = "request.awaiting_budget"


def pause_council(writer, number, revision, seal, after=0, operation=None):
    """Append the owner's pause independently of the coordinator lease."""
    boundary = {"round": number, "brief_revision": revision, "seal_seq": seal, "resume_seq": after}
    request = _operation(boundary, operation)
    while True:
        council = CouncilReview.read(writer)
        council.require_owner(writer.parent)
        if not council.live:
            raise ValueError("Live pause requires a council opened with the live control protocol")
        for event in council.events:
            if event["kind"] == "owner.paused" and event["body"]["operation"] == request["operation"]:
                if event["body"] != request:
                    raise ValueError("Operation ID already used for a different pause")
                return council.pause_receipt(event)
        if council.active_boundary() != boundary:
            raise ValueError("Stale council round, brief revision or seal")
        if council.pause is not None:
            raise ValueError("This council is already paused")
        tail = council.events[-1]["seq"]
        try:
            seq = writer.journal.append(
                stream=writer.id, workspace=writer.workspace, parent=writer.parent,
                category=writer.category, expected_tail=tail, command=f"pause-{request['operation']}",
                kind="owner.paused", body=request,
            )
        except JournalConflict:
            if CouncilReview.read(writer).events[-1]["seq"] <= tail:
                raise
        else:
            return council.pause_receipt({"seq": seq, "body": request})


def pause_decision(action, pause_seq, operation=None, question=None, reason=None, retry=None, *, reuse_late_ballots=False):
    if action not in {"continue", "redirect", "end"}:
        raise ValueError("Choose redirect or end for review of a live pause")
    if action == "redirect":
        if not question or not question.strip() or not reason or not reason.strip():
            raise ValueError("Redirect requires a new question and a reason")
    elif question is not None or reason is not None:
        raise ValueError("A new question and reason belong to a redirect")
    request = {"action": action, "pause_seq": pause_seq}
    if reuse_late_ballots:
        if action != "continue":
            raise ValueError("Reuse late ballots only when continuing the paused brief")
        request["reuse_late_ballots"] = True
    if action == "redirect":
        request.update(question=question.strip(), reason=reason.strip())
    if retry is not None:
        if action == "end":
            raise ValueError("Closing a paused council does not retry a request")
        request["retry_unknown_at"] = retry
    return _operation(request, operation)


@dataclass
class CouncilReview:
    council_id: str
    events: list[dict]
    writer: JournalWriter | None = None
    recovered: dict[tuple[str, str | None], RecoveredCouncilReply] = field(default_factory=dict)
    replayable_phase_roots: set[int] = field(default_factory=set)
    prior_finding_links: dict[int, list[dict]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if (
            not self.events
            or self.events[0]["kind"] != "council.opened"
            or self.opened.get("version") not in OWNER_VERSIONS
        ):
            raise ValueError("This council was not opened for owner review")
        if "preset_sources" in self.opened:
            from wairu.sessions.council_presets import validate_preset_sources

            validate_preset_sources(self.opened.get("preset"), self.opened["preset_sources"])
            last = self.events[-1]
            if last["kind"] == "council.closed" and last["body"].get("preset_sources") != self.opened["preset_sources"]:
                raise ValueError("The Council memo changed the admitted preset sources")
        if "pause_between_rounds" in self.opened and type(self.opened["pause_between_rounds"]) is not bool:
            raise ValueError("Invalid recorded council round policy")
        if self.opened["version"] == BALLOT_RETRY_VERSION:
            from wairu.sessions.council_ballot_retry import load_ballot_retry_parent, verify_ballot_retry

            if ("ballot_retry" not in self.opened
                    or self.opened.get("ballot_retry_base_version") not in {
                        LIVE_VERSION, QUORUM_COUNCIL_VERSION, CITATION_COUNCIL_VERSION, CITATION_COVERAGE_VERSION,
                    }):
                raise ValueError("Invalid Council ballot retry protocol")
            verify_ballot_retry(self.council_id, self.events)
            if self.writer:
                with self.writer.journal.transaction() as db:
                    load_ballot_retry_parent(db, self.writer.workspace, self.opened["ballot_retry"])
        elif {"ballot_retry", "ballot_retry_base_version"} & self.opened.keys():
            raise ValueError("Council ballot retry needs its own opening protocol")
        if "provider_checkpoint_batch_size" in self.opened:
            size = self.opened["provider_checkpoint_batch_size"]
            if type(size) is not int or size < 1:
                raise ValueError("Invalid recorded council provider checkpoint batch size")
        if "seat_receipt_batch_size" in self.opened:
            size = self.opened["seat_receipt_batch_size"]
            if type(size) is not int or size < 1:
                raise ValueError("Invalid recorded council seat receipt batch size")
        if "max_parallel" in self.opened:
            from wairu.sessions.council import council_parallelism

            limit = council_parallelism(self.opened["max_parallel"])
            if (roster := self.opened.get("roster_preview")) is not None and roster.get("max_parallel") != limit:
                raise ValueError("Recorded council parallelism differs from the admitted roster")
        if generation := self.opened.get("generation_policy"):
            from wairu.sessions.council import council_generation_policy

            cap = self.opened.get("generation_output_limit")
            roster = self.opened.get("roster_preview")
            if (not isinstance(generation, dict) or generation.keys() - {
                    "max_output_tokens", "count_reasoning_tokens", "reasoning_tokens", "output_budget_fit",
                    "context_preflight", "structured_ballots", "fit_darwin_advice",
                    "line_citations", "constrain_line_citations", "strict_numbered_ballots", "reserve_output_context",
                    "refit_output_on_context_refusal", "tokenizer_seat_time_fraction",
                    "prior_ballot_field_bytes", "peer_ballot_field_bytes", "facilitator_ballot_field_bytes",
                    "shared_ballot_budget_bytes",
                    "include_prior_ballot_tally", "deduplicate_citations", "fit_model_output", "require_quote_citation_array",
                    "correct_citation_entries", "include_prior_citation_feedback", "citation_feedback_version",
                    "include_prior_output_feedback", "output_feedback_version",
                    "ballot_field_chars",
                    "ballot_max_citations", "constrain_finding_lines", "constrain_question_quotes", "verified_reply_max_bytes",
                    "stop_on_transport_failure", "enforce_output_budget", "hold_read_timeouts", "stop_after_stable_rounds",
                } or generation != council_generation_policy(**generation)
                or generation.get("structured_ballots") == "auto"
                or (isinstance(native_seats := generation.get("structured_ballots"), list)
                    and not set(native_seats) <= {row["seat"] for row in self.opened["roster"]})
                or type(cap) is not int or not 0 < cap <= generation["max_output_tokens"]
                or (roster is not None and (roster.get("generation_policy") != generation
                                            or roster.get("output_token_limit") != cap))):
                raise ValueError("Recorded council generation limits differ from the admitted request")
        stable_rounds = (generation or {}).get("stop_after_stable_rounds", 0)
        if stable_rounds and (
            not self.automatic or self.opened["round_limit"] < 2 or self.profiled_worktree or self.workflow_owned
            or self.finding_owned or any(key in self.opened for key in (
                "private_council", "consultation", "decision_method", "ballot_retry", "poll",
            ))
        ):
            raise ValueError("Recorded council stability policy requires automatic standalone voting")
        stability_history = []
        seals = self.seals
        for seal in seals:
            body = seal["body"]
            if body.get("decision", {}).get("stop_reason") == TRANSPORT_FAILURE_STOP and (
                not (generation or {}).get("stop_on_transport_failure")
                or not terminal_seal(body, self.opened["round_limit"])
            ):
                raise ValueError("Recorded council stop differs from its admitted policy")
            decision = body.get("decision", {})
            if decision.get("stop_reason") == RANKED_SEARCH_REVOKED:
                if not self.workflow_owned or seal["seq"] != seals[-1]["seq"]:
                    raise ValueError("A ranked-search revocation ends the workflow Council")
                terminal_seal(body, self.opened["round_limit"])
            stability_history.append(decision)
            expected = (stable_round_evidence(stability_history, stable_rounds)
                        if body["round"] < self.opened["round_limit"] else None)
            if (decision.get("round_stability") != expected
                    or (decision.get("stop_reason") == STABLE_ROUND_STOP) != (expected is not None)):
                raise ValueError("Recorded stability stop differs from its preceding sealed rounds")
            if expected is not None:
                terminal_seal(body, self.opened["round_limit"])
        if any(seal["body"]["decision"].get("stop_reason") == STABLE_ROUND_STOP for seal in seals[:-1]):
            raise ValueError("A settled council cannot continue beyond its stability stop")
        if "council_output_token_limit" in self.opened:
            limit = self.opened["council_output_token_limit"]
            output = self.opened.get("generation_output_limit", (self.opened.get("roster_preview") or {}).get("output_token_limit"))
            if (not self.opened.get("budget_id") or type(limit) is not int or limit < 1
                    or (output is not None and (type(output) is not int or not 0 < output <= limit))):
                raise ValueError("Invalid recorded Council budget ceiling")
        if self.require_citations:
            self._verify_citation_policy()
        elif ({"citation_policy", "citation_base_version"} & self.opened.keys()
              or (self.opened.get("source_packet") or {}).get("required_rationale")):
            raise ValueError("Recorded citation policy requires its council protocol")
        if "consultation" in self.opened:
            self._verify_consultation()
        if self.opened.get("model_identity_policy", VLLM_IDENTITY_POLICY) != VLLM_IDENTITY_POLICY:
            raise ValueError("Unknown recorded council model identity policy")
        if "citation_offset_policy" in self.opened and (
            self.opened["citation_offset_policy"] != CITATION_OFFSET_POLICY or not self.opened.get("source_packet")
        ):
            raise ValueError("Invalid recorded citation offset policy")
        if self.contract_version == QUORUM_COUNCIL_VERSION:
            opened = self.opened
            roster = opened.get("roster_preview") or {}
            quorum = opened.get("quorum")
            voting_version = opened.get("voting_version")
            if (
                type(voting_version) is not int or (not LIVE_VERSION <= voting_version < QUORUM_COUNCIL_VERSION
                                                   and voting_version not in _MANAGED_OPENROUTER_VERSIONS)
                or type(opened.get("pause_between_rounds")) is not bool
                or quorum != council_quorum(quorum, [seat["name"] for seat in opened["pinned_seats"]])
                or roster.get("quorum") != quorum
                or (opened.get("preset") is not None and opened["preset"].get("quorum") != quorum)
                or roster.get("sha256") != contract_digest({
                    key: val for key, val in roster.items() if key not in {"sha256", "ballot_instructions"}
                })
            ):
                raise ValueError("Recorded council quorum differs from its reviewed roster")
        elif "quorum" in self.opened or (self.opened.get("preset") or {}).get("quorum") is not None:
            raise ValueError("Recorded council quorum requires its voting protocol")
        if "poll" in self.opened:
            from wairu.sessions.council_polls import validate_poll_opening

            validate_poll_opening(self.council_id, self.opened)
        if "evidence_requests" in self.opened and (
            type(self.opened["evidence_requests"]) is not int or self.opened["evidence_requests"] != REQUEST_PROTOCOL
            or not self.live or type(self.opened.get("pause_between_rounds")) is not bool
        ):
            raise ValueError("Invalid council evidence request protocol")
        if "decision_method" in self.opened:
            from wairu.sessions.worktree_advice import reviewer_prompts_digest

            opened = self.opened
            method = opened["decision_method"]
            roster = opened.get("roster_preview", {})
            rounds = method_rounds(method, len(opened.get("pinned_seats", ())), bool(opened.get("pinned_facilitator")))
            calls = [row.get("ballots", row["calls"]) for row in roster.get("seats", ()) if row["role"] == "voter"]
            if (
                not self.ordered or not self.live or opened.get("order") != "fixed" or opened.get("knowledge")
                or opened.get("pause_between_rounds") is not False or opened.get("round_limit") != rounds
                or roster.get("decision_method") != method or calls != [
                    method_calls(method, i, rounds) for i in range(len(opened["pinned_seats"]))
                ]
                or roster.get("decision_prompts_sha256") != reviewer_prompts_digest(
                    opened["voter_system"], opened["facilitator_system"],
                )
            ):
                raise ValueError("Invalid recorded decision method")
        if self.ordered:
            opened, roster = self.opened, self.opened.get("roster_preview")
            base = self.base_version
            by_facilitator = self.voting_version == FACILITATOR_ORDER_VERSION
            order = "facilitator" if by_facilitator else "fixed"
            knowledge = opened.get("knowledge") if by_facilitator else (
                "latest" if self.voting_version == LATEST_KNOWLEDGE_VERSION else None
            )
            preset = opened.get("preset")
            if (
                type(base) is not int
                or (base != LIVE_VERSION and not SCHEDULED_STREAM_VERSION <= base <= WORKFLOW_POOL_COUNCIL_VERSION
                    and base not in _FINDING_VERSIONS and base not in _MANAGED_OPENROUTER_VERSIONS)
                or opened.get("order") != order or type(opened.get("pause_between_rounds")) is not bool
                or opened.get("knowledge") != knowledge or knowledge not in (None, "latest")
                or (by_facilitator and (not opened.get("pinned_facilitator") or opened["round_limit"] < 2))
                or not isinstance(roster, dict) or roster.get("order") != opened["order"]
                or roster.get("knowledge") != knowledge
                or roster.get("sha256") != contract_digest({
                    key: val for key, val in roster.items() if key not in {"sha256", "ballot_instructions"}
                })
                or [row["name"] for row in opened["pinned_seats"]]
                != [row["name"] for row in roster["seats"] if row["role"] == "voter"]
                or (preset and (preset.get("order") != opened["order"] or preset.get("knowledge") != knowledge))
            ):
                raise ValueError("Recorded council has an invalid ordered roster")
        wire_protocol = self.opened.get("source_protocol") if self.live else self.opened["version"]
        if (wire_protocol in BLIND_SWARM_PROTOCOLS) != ("blind_swarm" in self.opened):
            raise ValueError("Invalid blind swarm council protocol")
        version = passage_protocol(self.opened) if self.live else wire_protocol
        if (self.live and version not in {GIT_REVISIONS_PROTOCOL, RESEARCH_PROTOCOL, MIXED_RESEARCH_PROTOCOL}
                and version not in range(3, WORKSPACE_SOURCE_PROTOCOL + 1)):
            raise ValueError("Recorded council is missing its source protocol")
        if wire_protocol in BLIND_SWARM_PROTOCOLS:
            if not self.live or type(self.opened.get("pause_between_rounds")) is not bool:
                raise ValueError("Blind swarm evidence requires a recorded review policy")
            validate_blind_swarm(self.opened.get("review_evidence"), self.opened["blind_swarm"])
            if wire_protocol in LINKED_BLIND_SWARM_PROTOCOLS:
                packet = self.opened.get("source_packet") or {}
                if not packet.get("worker_reads") or packet.get("sha256") != contract_digest({
                    key: value for key, value in packet.items() if key != "sha256"
                }):
                    raise ValueError("Linked blind findings require an admitted worker read grant")
                if has_checked_grants(packet) != (wire_protocol in CHECKED_BLIND_BALLOTS_PROTOCOLS):
                    raise ValueError("The checked source grants differ from the recorded Council protocol")
                if has_checked_values(packet) != (wire_protocol == CHECKED_RESULT_VALUES_PROTOCOL):
                    raise ValueError("The checked result values differ from the recorded Council protocol")
                if wire_protocol in CHECKED_BLIND_BALLOTS_PROTOCOLS:
                    validate_checked_grants(packet, finding_origins(self.opened["blind_swarm"]))
        if transport := self.stream_transport:
            roster = self.opened.get("roster_preview")
            if (
                self.opened.get("transport") != transport
                or not self.opened.get("budget_id") or not isinstance(roster, dict)
                or roster.get("transport") != transport
                or roster.get("budget_id") != self.opened["budget_id"]
                or roster.get("sha256") != contract_digest({
                    key: val for key, val in roster.items() if key not in {"sha256", "ballot_instructions"}
                })
            ):
                raise ValueError("Recorded council has an invalid guarded stream roster")
        elif "transport" in self.opened:
            raise ValueError("Recorded council uses an unsupported transport contract")
        if self.managed_openrouter:
            from wairu.sessions.council import Seat

            opened = self.opened
            roster = opened.get("roster_preview") or {}
            pins = [*opened["pinned_seats"]]
            if opened.get("pinned_facilitator"):
                pins.append(opened["pinned_facilitator"])
            seats = [Seat.from_record(pin) for pin in pins]
            rows = roster.get("seats", ())
            if (not opened.get("budget_id") or roster.get("budget_id") != opened["budget_id"]
                    or type(opened.get("pause_between_rounds")) is not bool or not any(seat.openrouter_quote for seat in seats)
                    or len(rows) != len(pins)
                    or any({key: row.get(key) for key in pin} != pin for pin, row in zip(pins, rows, strict=True))
                    or any(seat.openrouter_quote and (
                        not seat.destination_revision or seat.instance != seat.openrouter_quote["configured_instance"]
                        or seat.adapter not in {seat.instance, seat.openrouter_quote["provider"]}
                        or seat.openrouter_quote["output_limit"] != roster.get("output_token_limit")
                    ) for seat in seats)
                    or roster.get("sha256") != contract_digest({
                        key: val for key, val in roster.items() if key not in {"sha256", "ballot_instructions"}
                    })):
                raise ValueError("Recorded managed OpenRouter council has an invalid quote roster")
        if self.profiled_worktree:
            from wairu.sessions.worktree_advice import (
                WORKTREE_REVIEW_OPTIONS, WORKTREE_REVIEW_QUESTION, WORKTREE_REVIEW_SCHEMA, pinned_council_id,
            )

            packet = self.opened.get("review_evidence", {})
            if (
                packet.get("schema") != WORKTREE_REVIEW_SCHEMA or not packet.get("reviewer_profile_sha256")
                or packet.get("sha256") != contract_digest({key: val for key, val in packet.items() if key != "sha256"})
                or pinned_council_id(packet) != self.council_id
                or self.opened.get("question") != WORKTREE_REVIEW_QUESTION
                or tuple(self.opened.get("options", ())) != WORKTREE_REVIEW_OPTIONS
                or self.opened.get("source_packet") is not None or self.opened.get("owner_parent") != "local-cli"
            ):
                raise ValueError("Recorded council has an invalid pinned worktree admission")
        if self.workflow_owned:
            effect = self.opened.get("workflow")
            if (
                not isinstance(effect, dict)
                or set(effect) != {"workflow", "step", "call_id", "request_sha256"}
                or effect["call_id"] != self.council_id
                or self.opened.get("owner_parent") != f"workflow-{effect['workflow']}"
            ):
                raise ValueError("Recorded council has an invalid workflow admission")
        if self.finding_owned:
            from wairu.sessions.tower_finding_councils import validate_opening

            validate_opening(self.council_id, self.opened)
        elif "finding_review" in self.opened:
            raise ValueError("Recorded council uses an unsupported Tower finding protocol")
        if self.pooled:
            from wairu.sessions.council import Seat

            opened = self.opened
            pins = opened["pinned_seats"] + ([opened["pinned_facilitator"]] if opened["pinned_facilitator"] else [])
            rows = opened["roster_preview"]["seats"]
            seats = [Seat.from_record(pin) for pin in pins]
            if (
                not any(seat.pool for seat in seats) or type(opened.get("pause_between_rounds")) is not bool
                or len(rows) != len(pins)
                or any({key: row.get(key) for key in pin} != pin for pin, row in zip(pins, rows, strict=True))
            ):
                raise ValueError("Recorded council pool differs from its reviewed roster")
        if version in {7, 8, 9, WORKSPACE_SOURCE_PROTOCOL, GIT_REVISIONS_PROTOCOL, RESEARCH_PROTOCOL, MIXED_RESEARCH_PROTOCOL}:
            opening_packet = packet_at(self.events, self.events[0]["seq"])
            if version == 9 and not opening_packet.get("search_hits"):
                raise ValueError("Recorded ranked evidence packet has no search origins")
        if version == 6 or self.opened.get("voter_roles"):
            roles = self.opened.get("voter_roles")
            base = self.opened.get("voter_system")
            if (
                not isinstance(roles, dict) or not roles or not isinstance(base, str)
                or contract_digest(roles) != self.opened.get("voter_roles_sha256")
                or base != self.opened.get("ballot_instructions")
            ):
                raise ValueError("Recorded council voting role contract is incomplete or changed")
            names = {seat["name"] for seat in self.opened["pinned_seats"]}
            for name, role in roles.items():
                if name not in names or not isinstance(role, dict) or not isinstance(role.get("instructions"), str):
                    raise ValueError("Recorded council voting role has no matching seat or instructions")
                system = base + "\n\n" + role["instructions"]
                if hashlib.sha256(system.encode()).hexdigest() != role.get("system_sha256"):
                    raise ValueError("Recorded council voting instructions changed")
                if "persona" in role:
                    from wairu.sessions.coordination_roles import recorded_role_selector

                    recorded_role_selector(role)

    @classmethod
    def read(cls, writer: JournalWriter) -> CouncilReview:
        events = list(writer.journal.replay(writer.workspace, writer.category, writer.id))
        return cls(writer.id, events, writer)

    @property
    def opened(self) -> dict:
        return self.events[0]["body"]

    @property
    def seals(self) -> list[dict]:
        return [e for e in self.events if e["kind"] == "round.sealed"]

    @property
    def review_version(self) -> int:
        return self.opened.get("ballot_retry_base_version", self.opened["version"])

    @property
    def require_citations(self) -> bool:
        return self.review_version in (CITATION_COUNCIL_VERSION, CITATION_COVERAGE_VERSION)

    @property
    def contract_version(self) -> int:
        return self.opened["citation_base_version"] if self.require_citations else self.review_version

    def _verify_citation_policy(self):
        from wairu.sessions.council_roles import RATIONALE_CITATION_INSTRUCTIONS, RATIONALE_LINE_CITATION_INSTRUCTIONS

        opened = self.opened
        roster = opened.get("roster_preview") or {}
        version = opened.get("citation_base_version")
        generation = opened.get("generation_policy") or {}
        coverage = self.review_version == CITATION_COVERAGE_VERSION
        policy = REQUIRED_RATIONALE_POLICY if coverage else RATIONALE_CITATION_POLICY
        line_citations = generation.get("line_citations")
        instructions = RATIONALE_LINE_CITATION_INSTRUCTIONS if line_citations else RATIONALE_CITATION_INSTRUCTIONS
        if (
            type(version) is not int or not LIVE_VERSION <= version < CITATION_COUNCIL_VERSION
            or opened.get("citation_policy") != policy
            or roster.get("citation_policy") != policy
            or roster.get("sha256") != contract_digest({
                key: value for key, value in roster.items() if key not in {"sha256", "ballot_instructions"}
            })
            or type(opened.get("pause_between_rounds")) is not bool
            or not isinstance(opened.get("voter_system"), str)
            or not opened["voter_system"].endswith(instructions)
        ):
            raise ValueError("Recorded citation policy differs from the admitted council roster")
        packet = packet_at(self.events, self.events[0]["seq"])
        voters = [seat["name"] for seat in opened["pinned_seats"]]
        require_citation_sources(packet, voters, max_citations=generation.get("ballot_max_citations"))
        required = packet.get("required_rationale")
        if bool(required) != coverage or roster.get("required_rationale") != required:
            raise ValueError("Required rationale passages differ from the admitted council roster")

        def verify_vote(record):
            verify_rationale_citations(record, packet)
            if generation.get("correct_citation_entries") and not record.get("carried_from"):
                verify_quote_citation_bindings(
                    record, packet, correct_offsets=opened.get("citation_offset_policy") == CITATION_OFFSET_POLICY,
                    deduplicate=generation.get("deduplicate_citations", False),
                )
            elif "citation_entry_corrections" in record:
                raise ValueError("A counted council vote has an unadmitted quote binding correction")

        for event in self.events[1:]:
            kind, body = event["kind"], event["body"]
            if kind == "owner.decided" and "applied_sources" in body:
                successor = packet_at(self.events, event["seq"])
                require_citation_sources(successor, voters, max_citations=generation.get("ballot_max_citations"))
                if coverage:
                    required, stranded = remap_required_rationale(packet, body["applied_sources"]["mapping"])
                    if stranded or successor.get("required_rationale") != required:
                        raise ValueError("Refreshed sources changed the required rationale passages")
                elif successor.get("required_rationale"):
                    raise ValueError("Required rationale passages require their recorded council protocol")
                packet = successor
            elif kind in ("seat.returned", "seat.carried") and body["record"]["status"] == "voted":
                verify_vote(body["record"])
            elif kind == "round.sealed":
                decision = body["decision"]
                if decision.get("citation_policy") != policy:
                    raise ValueError("Sealed council round differs from its admitted citation policy")
                for record in decision["seats"]:
                    if record["status"] == "voted":
                        verify_vote(record)

    def _verify_consultation(self):
        opened = self.opened
        contract, question = opened["consultation"], opened.get("question")
        if (
            not valid_consultation(contract) or not isinstance(question, str) or opened.get("options") != []
            or not opened.get("private_council") or opened.get("pinned_facilitator") or self.knowledge == "latest"
            or any(opened.get(key) for key in ("quorum", "citation_policy", "decision_method"))
        ):
            raise ValueError("Invalid recorded private Council consultation opening")
        packet = opened.get("source_packet")
        if "source_sha256" in contract:
            require_consultation_packet(
                packet, contract["source_sha256"], (row["seat"] for row in opened["roster"]),
                require_source_citations=contract.get("require_source_citations", False),
                conversation=opened["private_council"]["parent"],
            )
        elif "source_packet" in opened:
            raise ValueError("A source packet needs a recorded consultation grant")
        memory_policy = (opened.get("preset") or {}).get("seat_memory")
        private_seats = (memory_policy or {}).get("spaces", {})
        selections = {}
        source_starts = {}
        source_returns = {}
        rounds = []
        record_prior = contract.get("record_prior_findings", False)
        retained = {}
        sealed_sources = {}
        prior_records = []
        prior_by_grant = {}
        if record_prior:
            ordinals = {row["seat"]: ordinal for ordinal, row in enumerate(opened["roster"], 1)}
            deliverables = {label: ordinal for ordinal, label in enumerate(contract["deliverables"], 1)}

        def validate_record(row):
            if row["status"] == "consulted":
                entries = {key: packet["entries"][key] for key in packet["seats"][row["seat"]]} if packet else None
                validate_findings(row.get("findings"), contract, question, entries)

        for event in self.events[1:]:
            kind, body = event["kind"], event["body"]
            if kind == "seat.started" and packet:
                if body["seat"] not in packet["seats"] or body.get("source_entries") != packet["seats"][body["seat"]]:
                    raise ValueError("Recorded consultation request has different source grants")
                source_starts[body["round"], body["seat"], body.get("attempt", 1)] = body["brief_sha256"]
                if record_prior:
                    if body["round"] != len(rounds) + 1:
                        raise ValueError("Recorded Council prior findings need an earlier sealed round")
                    grant = frozenset(body["source_entries"])
                    if grant not in prior_by_grant:
                        prior_by_grant[grant] = prior_finding_refs(scoped_prior_findings(
                            prior_records, retained, len(rounds), contract, packet["seats"], grant,
                        ))
                    expected = prior_by_grant[grant]
                    if contract_digest(body.get("prior_finding_refs")) != contract_digest(expected):
                        raise ValueError("Recorded Council prior findings differ from the scoped sealed selection")
                    self.prior_finding_links[event["seq"]] = [
                        {"round": ref["round"], "ordinal": ordinals[ref["seat"]],
                         "deliverable": deliverables[ref["deliverable"]], "cited": "citation" in ref,
                         **sealed_sources[ref["round"], ref["seat"]]}
                        for ref in expected
                    ]
                elif "prior_finding_refs" in body:
                    raise ValueError("Recorded Council prior findings require the admitted receipt policy")
            if kind == "seat.started" and body["seat"] in private_seats:
                pins = body.get("memory_selection")
                if not isinstance(pins, list) or len(pins) > memory_policy["top_k"]:
                    raise ValueError("Invalid recorded Council memory selection")
                selections[body["round"], body["seat"], body.get("attempt", 1)] = pins
            elif kind == "seat.returned":
                row = body["record"]
                attempt_key = body["round"], row["seat"], row.get("attempt", 1)
                if packet:
                    delivery = row.get("source_delivery")
                    if not isinstance(delivery, dict):
                        raise ValueError("Recorded consultation source delivery is missing")
                    delivery_status = delivery.get("status")
                    if (attempt_key not in source_starts
                            or delivery.get("brief_sha256") != source_starts[attempt_key]
                            or delivery.get("packet_sha256") != packet["sha256"]
                            or delivery_status not in ("returned", "denied", "unconfirmed")
                            or delivery.get("entries") != (packet["seats"][row["seat"]] if delivery_status == "returned" else [])
                            or (row["status"] == "consulted" and delivery_status != "returned")):
                        raise ValueError("Recorded consultation source delivery differs from its request")
                    source_returns[attempt_key] = (event["seq"], row)
                if row["seat"] in private_seats:
                    chosen = selections.get(attempt_key)
                    admitted = row.get("memory_admitted")
                    if (chosen is None or row.get("findings_audience") != "owner"
                            or admitted not in ([], chosen)
                            or (row["status"] == "consulted" and admitted != chosen)):
                        raise ValueError("Council finding differs from its private memory admission")
                validate_record(row)
            elif kind == "round.sealed":
                decision = body["decision"]
                for row in decision["seats"]:
                    if packet:
                        number, name = body["round"], row["seat"]
                        returned = source_returns.get((number, name, row.get("attempt", 1)))
                        if returned is None or returned[1] != row:
                            raise ValueError("Sealed consultation source outcome differs from its returned receipt")
                        if record_prior and row["status"] == "consulted" and name not in private_seats:
                            sealed_sources[number, name] = {"return_sequence": returned[0], "seal_sequence": event["seq"]}
                    validate_record(row)
                expected = consultation_round(question, contract, decision["seats"])
                if any(decision.get(key) != value for key, value in expected.items()):
                    raise ValueError("Sealed Council consultation differs from its admitted brief")
                rounds.append(decision)
                if record_prior:
                    prior_records = [row for row in decision["seats"] if row["seat"] not in private_seats]
                    retain_verified_findings(retained, prior_records, body["round"])
                    prior_by_grant.clear()
            elif kind == "council.closed":
                expected = (consultation_round(question, contract, []) | {"status": "ended"}
                            if body.get("status") == "ended" else rounds[-1] if rounds else {})
                if not expected or body.get("rounds") != rounds or any(
                    body.get(key) != expected[key] for key in ("schema", "question", "consultation", "status", "seats")
                ):
                    raise ValueError("Closed Council consultation differs from its sealed findings")

    @property
    def voting_version(self) -> int:
        if self.contract_version == QUORUM_COUNCIL_VERSION:
            return self.opened["voting_version"]
        return self.contract_version

    @property
    def ordered(self) -> bool:
        return self.voting_version in (ORDERED_VERSION, LATEST_KNOWLEDGE_VERSION, FACILITATOR_ORDER_VERSION)

    @property
    def knowledge(self) -> str:
        return "latest" if self.ordered and self.opened.get("knowledge") == "latest" else "previous-round"

    @property
    def base_version(self) -> int | None:
        return self.opened.get("base_version") if self.ordered else self.voting_version

    @property
    def live(self) -> bool:
        return self.voting_version >= LIVE_VERSION

    @property
    def stream_transport(self) -> str | None:
        return _STREAM_TRANSPORTS.get(self.base_version)

    @property
    def pooled(self) -> bool:
        if self.stream_transport == MANAGED_OPENROUTER_STREAM_TRANSPORT:
            return any(seat.get("pool") for seat in (
                *self.opened["pinned_seats"], self.opened.get("pinned_facilitator") or {},
            ))
        return self.stream_transport == POOLED_STREAM_TRANSPORT

    @property
    def managed_openrouter(self) -> bool:
        return self.base_version in _MANAGED_OPENROUTER_VERSIONS

    @property
    def profiled_worktree(self) -> bool:
        return self.base_version in {PROFILED_WORKTREE_VERSION, PROFILED_POOL_WORKTREE_VERSION}

    @property
    def workflow_owned(self) -> bool:
        return self.base_version in {WORKFLOW_COUNCIL_VERSION, WORKFLOW_POOL_COUNCIL_VERSION}

    @property
    def finding_owned(self) -> bool:
        return self.base_version in _FINDING_VERSIONS

    @property
    def automatic(self) -> bool:
        return (self.workflow_owned or self.profiled_worktree or self.finding_owned
                or self.opened.get("pause_between_rounds") is False)

    @property
    def pause(self) -> dict | None:
        if self.live and self.events[-1]["kind"] != "council.closed":
            for event in reversed(self.pending_events()):
                if event["kind"] == "owner.pause_resolved":
                    break
                if event["kind"] == "owner.paused":
                    return event
        return None

    @property
    def live_redirect(self) -> dict | None:
        for event in reversed(self.pending_events()):
            if event["kind"] == "owner.pause_resolved" and event["body"]["request"]["action"] == "redirect":
                return event
        return None

    def active_boundary(self) -> dict | None:
        if not self.live or self.events[-1]["kind"] in {"round.sealed", "council.closed"}:
            return None
        resume = next(
            (e["seq"] for e in reversed(self.pending_events()) if e["kind"] == "owner.pause_resolved"),
            0,
        )
        if redirect := self.live_redirect:
            return {
                **{key: redirect["body"][key] for key in ("round", "brief_revision", "seal_seq")},
                "resume_seq": resume,
            }
        if self.seals:
            seal = self.seals[-1]
            decision = next(
                (e["body"] for e in self.pending_events() if e["kind"] == "owner.decided"),
                None,
            )
            if decision is None and not self.automatic:
                return None
            return {
                "round": seal["body"]["round"] + 1,
                "brief_revision": (
                    decision["brief_revision"] + int(decision["action"] == "redirect")
                    if decision else seal["body"]["decision"]["brief_revision"]
                ),
                "seal_seq": seal["seq"],
                "resume_seq": resume,
            }
        return {"round": 1, "brief_revision": 1, "seal_seq": 0, "resume_seq": resume}

    def active_question(self) -> str:
        if redirect := self.live_redirect:
            return redirect["body"]["request"]["question"]
        if self.seals:
            for event in self.pending_events():
                if event["kind"] == "owner.decided" and event["body"]["action"] == "redirect":
                    return event["body"]["question"]
            return self.seals[-1]["body"]["decision"]["question"]
        return self.opened["question"]

    def pause_receipt(self, event) -> dict:
        return {"council_id": self.council_id, "pause_seq": event["seq"], **event["body"]}

    def resolved_pause(self, request):
        for event in self.events:
            if event["kind"] == "owner.pause_resolved":
                original = event["body"]["request"]
            elif event["kind"] == "council.closed":
                original = event["body"].get("ended_by_pause")
            else:
                continue
            if original and original["operation"] == request["operation"]:
                if original != request:
                    raise ValueError("Operation ID already used for a different pause decision")
                return event
        return None

    async def resolve_pause(self, writer, request):
        """Consume an observed pause under the coordinator lease."""
        from wairu.sessions.council_openai_response import stored_council_requests

        self.require_owner(writer.parent)
        if "private_council" in self.opened and request["action"] == "redirect":
            raise ValueError("A private Council uses its original question and evidence")
        if self.profiled_worktree and request["action"] == "redirect":
            raise ValueError("The pinned worktree review question and round policy are fixed")
        if self.finding_owned and request["action"] == "redirect":
            raise ValueError("The Tower finding council's reviewed question is fixed")
        if "poll" in self.opened and request["action"] == "redirect":
            raise ValueError("The named poll's question is fixed. Open a new poll for a different question.")
        if "ballot_retry" in self.opened and request["action"] == "redirect":
            raise ValueError("A Council ballot retry keeps its original question and evidence")
        if self.decision_method and request["action"] == "redirect":
            raise ValueError("The recorded decision method uses its original question")
        if event := self.resolved_pause(request):
            if event["kind"] == "council.closed":
                return event["body"]
            if seal := next((e for e in self.seals if e["seq"] > event["seq"]), None):
                history = [e for e in self.seals if e["seq"] <= seal["seq"]]
                if not terminal_seal(seal["body"], self.opened["round_limit"]):
                    return self.report(history, awaiting=True)
                if self.events[-1]["kind"] == "council.closed":
                    return self.inspect()
            if self.pause:
                return self.inspect()
            return None
        pause = self.pause
        if not pause or pause["seq"] != request["pause_seq"]:
            raise ValueError("Stale or unavailable council pause cursor")
        action = request["action"]
        pending = self.unconfirmed()
        boundary = self.active_boundary()
        if action == "end":
            return {
                "council_id": self.council_id, "status": "ended",
                "rounds": [event["body"]["decision"] for event in self.seals],
                "seats": [], "question": self.active_question(), "options": self.opened["options"],
                "brief_revision": boundary["brief_revision"], "recommendation": None,
                **({"schema": CONSULTATION_SCHEMA,
                    "consultation": self.opened["consultation"]} if "consultation" in self.opened else {}),
                **({"order": self.opened["order"]} if self.ordered else {}),
                **({"knowledge": self.knowledge} if self.knowledge == "latest" else {}),
                **({"voter_roles": self.opened["voter_roles"]} if "voter_roles" in self.opened else {}),
                **({"poll": self.opened["poll"]} if "poll" in self.opened else {}),
                **({"decision_method": self.decision_method} if self.decision_method else {}),
                **({"evidence_requests": sealed_requests(self.council_id, self.seals)}
                   if "evidence_requests" in self.opened else {}),
                "ended_by_pause": request,
                "interrupted_round": {
                    **boundary, "unconfirmed": pending, "through_seq": writer.tail,
                    **self.paused_slots(),
                    **({"charges": self._pending_charges()} if self.pooled or self.managed_openrouter else {}),
                },
            }
        retry = request.get("retry_unknown_at")
        if retry is None and action == "continue":
            await self.recover_queued(writer)
            pending = self.unconfirmed()
        accepted = (await asyncio.to_thread(stored_council_requests, self)).keys()
        resumable = [item for item in pending if item["started_seq"] in accepted]
        if resumable and action == "redirect":
            raise ValueError("Continue the paused Council to recover its accepted OpenAI replies before changing the brief")
        retryable = [item for item in pending if item["started_seq"] not in accepted]
        if retryable and retry is None and not resumable:
            raise ValueError("A council request is unconfirmed. Use --retry-unknown-at with the current journal cursor.")
        if retry is not None and not retryable and resumable:
            raise ValueError("Continue without --retry-unknown-at to recover the accepted OpenAI Council response")
        if retry is not None and (retry != writer.tail or not retryable):
            raise ValueError("Stale retry cursor or no unconfirmed requests")
        if action == "redirect":
            if request["question"] == self.active_question():
                raise ValueError("A redirect must change the question")
            boundary["brief_revision"] += 1
        body = {**boundary, "request": request, "requests": retryable if retry is not None else []}
        if request.get("reuse_late_ballots"):
            if action != "continue" or self.knowledge == "latest":
                raise ValueError("Reuse requires the same brief and independent or previous-round voting")
            body["reused_ballot_sequences"] = list(self._late_ballots(pause, writer.tail + 1))
        await writer.record(f"resolve-pause-{request['operation']}", "owner.pause_resolved", body)
        self.events.append({"kind": "owner.pause_resolved", "body": body, "seq": writer.tail})
        return None

    def _late_ballots(self, pause, before):
        """Match settled valid responses to the exact starts that preceded this fence."""
        outcomes = {"consulted"} if "consultation" in self.opened else {"voted", "abstained"}
        boundary = (pause["body"]["round"], pause["body"]["brief_revision"])
        starts, matches = {}, {}
        for event in self.pending_events():
            sequence, body = event["seq"], event["body"]
            if sequence >= before:
                break
            if (body.get("round"), body.get("brief_revision")) != boundary:
                continue
            if event["kind"] == "seat.started" and sequence < pause["seq"]:
                starts[(body["seat"], body["attempt"])] = body
            if event["kind"] == "seat.returned" and body.get("late_at") == pause["seq"]:
                record = body["record"]
                start = starts.get((record["seat"], body["attempt"]))
                if (start and record["status"] in outcomes
                        and record.get("attempt") == body["attempt"]):
                    matches[sequence] = start
        return matches

    def reused_late_ballots(self) -> dict:
        """Recover the original request descriptors for explicitly adopted returns."""
        pauses, accepted = {}, {}
        for event in self.pending_events():
            kind, body = event["kind"], event["body"]
            if kind == "owner.paused":
                pauses[event["seq"]] = event
            if kind != "owner.pause_resolved":
                continue
            request = body["request"]
            if "reused_ballot_sequences" not in body and not request.get("reuse_late_ballots"):
                continue
            pause = pauses.get(request.get("pause_seq"))
            if (not pause or request.get("reuse_late_ballots") is not True or request.get("action") != "continue"
                    or self.knowledge == "latest"
                    or any(body[key] != pause["body"][key] for key in ("round", "brief_revision", "seal_seq"))):
                raise ValueError("Recorded late ballots do not match the continued pause")
            valid = self._late_ballots(pause, event["seq"])
            if body.get("reused_ballot_sequences") != list(valid):
                raise ValueError("Recorded late ballots differ from the accepted returns")
            accepted.update(valid)
        return accepted

    def eligible_events(self) -> list[dict]:
        redirect = self.live_redirect if self.live else None
        floor = redirect["seq"] if redirect else 0
        reused = self.reused_late_ballots()
        return [
            e for e in self.pending_events()
            if e["seq"] > floor and ("late_at" not in e["body"] or e["seq"] in reused)
        ]

    def paused_slots(self) -> dict:
        eligible = {event["seq"] for event in self.eligible_events()}
        slots = {"settled": [], "late": []}
        for event in self.pending_events():
            kind, body = event["kind"], event["body"]
            if kind not in {"seat.returned", "seat.carried", "facilitator.returned"}:
                continue
            if event["seq"] in eligible:
                group = "settled"
            elif "late_at" in body:
                group = "late"
            else:
                continue
            record = body.get("record", body)
            slots[group].append({
                "role": kind.partition(".")[0],
                "seat": record.get("seat"),
                "status": record["status"],
                "through_seq": event["seq"],
                "brief_revision": body["brief_revision"],
                **{key: body[key] for key in ("attempt", "late_at") if key in body},
            })
        return slots

    def report(self, seals: list[dict], *, awaiting: bool) -> dict:
        """Project a specific historical boundary. Later commands cannot change its votes."""
        last = seals[-1]
        history = [e["body"]["decision"] for e in seals]
        result = {**history[-1], "council_id": self.council_id, "rounds": history}
        if "evidence_requests" in self.opened:
            result["evidence_requests"] = sealed_requests(self.council_id, seals)
        for key in ("preset", "preset_sources", "roster_preview", "review_evidence", "voter_roles", "ballot_instructions", "transport",
                    "workflow", "finding_review", "poll", "ballot_retry", "decision_method", "blind_swarm", "citation_policy",
                    "generation_policy", "generation_output_limit", "council_output_token_limit", "max_parallel"):
            if key in self.opened:
                result[key] = self.opened[key]
        for key in ("budget", "spend"):
            if key in last["body"]:
                result[key] = last["body"][key]
        if awaiting:
            result.update(
                status="awaiting_owner",
                round_status=history[-1]["status"],
                boundary={
                    "round": len(history),
                    "seal_seq": last["seq"],
                    "brief_revision": history[-1]["brief_revision"],
                },
            )
        return result

    def inspect(self) -> dict:
        last = self.events[-1]
        if last["kind"] == "council.closed":
            return last["body"]
        if last["kind"] == "round.sealed" and last["body"]["round"] < self.opened["round_limit"] and not self.automatic:
            return self.report(self.seals, awaiting=True)
        pause = self.pause
        active = self.active_boundary()
        report = {
            "council_id": self.council_id,
            **({"preset_sources": self.opened["preset_sources"]} if "preset_sources" in self.opened else {}),
            **({"consultation": self.opened["consultation"]} if "consultation" in self.opened else {}),
            **({"poll": self.opened["poll"]} if "poll" in self.opened else {}),
            **({"ballot_retry": self.opened["ballot_retry"]} if "ballot_retry" in self.opened else {}),
            **({"decision_method": self.decision_method} if self.decision_method else {}),
            **({"quorum": self.opened["quorum"]} if "quorum" in self.opened else {}),
            **({"citation_policy": self.opened["citation_policy"]} if self.require_citations else {}),
            "status": "paused" if pause else "incomplete",
            "through_seq": last["seq"],
            "owner_decision": next(
                (
                    e["body"]
                    for e in reversed(self.pending_events())
                    if e["kind"] == "owner.decided"
                ),
                None,
            ),
            "unconfirmed": self.unconfirmed(),
            "events": self.events,
        }
        if report["unconfirmed"] and self.opened.get("recover_openai_stored_responses"):
            from wairu.sessions.council_openai_response import stored_council_requests

            accepted = stored_council_requests(self)
            for item in report["unconfirmed"]:
                if item["started_seq"] in accepted:
                    item["openai_response_accepted"] = True
        if waiting := self.waiting_for_budget(report["unconfirmed"]):
            report["budget_waiting"] = waiting
            starts = {entry["started_seq"] for entry in waiting}
            report["unconfirmed"] = [entry for entry in report["unconfirmed"] if entry["started_seq"] not in starts]
        if (self.writer and report["unconfirmed"]
                and (self.opened.get("generation_policy") or {}).get("hold_read_timeouts")):
            timed_out = self.read_timeout_starts(report["unconfirmed"])
            eligible = {event["seq"] for event in self.pending_events() if event["kind"] == "seat.started"
                        and event["body"].get("read_timeout_override") is True}
            for item in report["unconfirmed"]:
                if item["started_seq"] in timed_out:
                    item["failure"] = READ_TRANSPORT_TIMEOUT
                    if item["started_seq"] in eligible:
                        item["read_timeout_override"] = True
        if retry := self.undispatched_retry:
            report["authorized_retry"] = retry
        if active is not None:
            report["active"] = active
        if self.ordered:
            report["order"] = self.opened["order"]
        if self.knowledge == "latest":
            report["knowledge"] = self.knowledge
        if transport := self.stream_transport:
            report.update(transport=transport, budget_id=self.opened["budget_id"])
        if (self.pooled or self.managed_openrouter or (
            self.opened.get("budget_id") and (self.opened.get("generation_policy") or {}).get("verified_reply_max_bytes")
        )) and self.writer:
            from wairu.sessions.openrouter_recovery import COUNCIL_PHASE_RETRY, council_phase_retry
            from wairu.sessions.recorded_provider import provider_activity_fields, provider_outcomes_for_turn_in

            report["pending_round_charges"] = self._pending_charges()
            charges = {charge["owner"]: charge for charge in report["pending_round_charges"]}
            saved_owners = {owner for owner, charge in charges.items() if charge.get("completion_saved")}
            eligible = self.eligible_events()
            saved_starts = {
                event["seq"] for event in eligible
                if event["kind"] in {"seat.started", "facilitator.started"}
                and event["body"].get("budget_owner") in saved_owners
            }
            phases = {
                event["body"]["started_seq"]: event for event in eligible
                if event["kind"] == "seat.phase_started" and event["body"].get("budget_owner")
            }
            phase_retries = {event["body"]["retry_of"]: event["seq"] for event in eligible
                             if event["kind"] == COUNCIL_PHASE_RETRY}
            pending_phases = [phases[item["started_seq"]]["seq"] for item in report["unconfirmed"]
                              if item["started_seq"] in phases]
            observed = {}
            if pending_phases:
                with self.writer.journal.transaction() as db:
                    observed = provider_outcomes_for_turn_in(
                        db, self.council_id, council=True, after_attempt=min(pending_phases) - 1,
                    )
            for item in report["unconfirmed"]:
                original = item["started_seq"]
                if original in saved_starts:
                    item["completion_saved"] = True
                if phase := phases.get(original):
                    body = phase["body"]
                    charge = charges.get(body["budget_owner"])
                    item["phase"] = {"started_seq": phase["seq"], "name": body["phase"],
                                     "model_call": body["model_call"],
                                     "accounting": charge["state"] if charge else "unreserved",
                                     **({"phase_attempt": body["phase_attempt"]} if "phase_attempt" in body else {})}
                    if outcome := observed.get(phase["seq"]):
                        activity = provider_activity_fields(outcome)
                        if "stream_error_code" in activity:
                            item["phase"].update({key: activity[key] for key in ("status_code", "stream_error_code")
                                                  if key in activity})
                    if phase["seq"] in phase_retries:
                        item["phase"]["retry_authorized_at"] = phase_retries[phase["seq"]]
                    elif (charge and not charge.get("completion_saved")
                          and council_phase_retry(self, [item], phase["seq"], last["seq"], preview=True)):
                        item["phase"]["retryable"] = True
                    if charge and charge.get("completion_saved"):
                        item["completion_saved"] = True
        if pause:
            report["pause"] = self.pause_receipt(pause)
            report.update(self.paused_slots())
        return report

    def _pending_charges(self) -> list[dict]:
        from wairu.sessions.spending import BudgetLedger

        owners = {
            event["body"]["budget_owner"] for event in self.pending_events()
            if event["kind"] in {"seat.started", "seat.phase_started", "facilitator.started"}
            and "budget_owner" in event["body"]
        }
        if not owners or self.writer is None:
            return []
        ledger = BudgetLedger(self.writer.journal, self.writer.workspace)
        attempts = ledger.status(
            self.opened["budget_id"], attempts=True, owner_prefix=council_owner_prefix(self.council_id),
        )["attempts"]
        return [row for row in attempts if row["owner"] in owners]

    def command_event(self, operation: str) -> dict | None:
        for event in self.events:
            if event["kind"] == "owner.decided":
                request = event["body"]
            elif event["kind"] == "council.closed":
                request = event["body"].get("ended_by_owner")
            else:
                continue
            if request and request["operation"] == operation:
                return event
        return None

    def require_owner(self, parent: str) -> None:
        if self.opened["owner_parent"] != parent:
            raise ValueError("This council belongs to a different parent session")

    @property
    def decision_method(self) -> str | None:
        return self.opened.get("decision_method")

    def admit(self, intent: dict | None, parent: str) -> dict | None:
        """Return the original result on replay, or validate the boundary for further execution."""
        self.require_owner(parent)
        if "private_council" in self.opened and intent is not None and intent["action"] in {"redirect", "refresh"}:
            raise ValueError("A private Council uses its original question and evidence")
        if self.profiled_worktree and intent is not None:
            raise ValueError("The pinned worktree review question and round policy are fixed")
        if self.finding_owned and intent is not None:
            raise ValueError("The Tower finding council's reviewed question and round policy are fixed")
        if "poll" in self.opened and intent is not None:
            raise ValueError("A named poll has one frozen round. Use resume or open a new poll.")
        if self.decision_method and intent is not None:
            raise ValueError("The selected decision method uses fixed stages. Use resume to finish it.")
        if intent is None:
            last = self.seals[-1]["body"] if self.seals else None
            if self.automatic or (self.pooled and last and last["round"] == self.opened["round_limit"]) or (
                "private_council" in self.opened and last and terminal_seal(last, self.opened["round_limit"])
            ):
                return None
            return self.report(self.seals[:1], awaiting=True) if self.seals else None
        accepted = self.command_event(intent["operation"])
        if accepted:
            closed = accepted["kind"] == "council.closed"
            original = accepted["body"]["ended_by_owner"] if closed else accepted["body"]
            if {k: v for k, v in original.items() if k != "applied_sources"} != intent:
                raise ValueError("Operation ID already used for a different council decision")
            if closed:
                return accepted["body"]
        seals = self.seals
        if accepted:
            following = next((e for e in seals if e["seq"] > accepted["seq"]), None)
            if following:
                history = [e for e in seals if e["seq"] <= following["seq"]]
                if following["body"]["round"] < self.opened["round_limit"]:
                    return self.report(history, awaiting=True)
                if self.events[-1]["kind"] == "council.closed":
                    return self.events[-1]["body"]
                # The final seal survived a crash before publication. The owner can finish offline.
                return None
            return None
        if self.events[-1]["kind"] != "round.sealed" or not seals:
            raise ValueError("Council has no available owner-review boundary")
        latest = seals[-1]
        if (latest["seq"], latest["body"]["decision"]["brief_revision"]) != (
            intent["seal_seq"],
            intent["brief_revision"],
        ):
            raise ValueError("Stale council seal or brief revision")
        if latest["body"]["round"] >= self.opened["round_limit"]:
            raise ValueError("Council reached its round limit")
        if (
            intent["action"] == "redirect"
            and intent["question"] == latest["body"]["decision"]["question"]
        ):
            raise ValueError("A redirect must change the question")
        return None

    def pending_events(self) -> list[dict]:
        sealed = self.seals[-1]["seq"] if self.seals else 0
        return [e for e in self.events if e["seq"] > sealed]

    def ready_to_seal(self) -> bool:
        events = self.eligible_events()
        returned = {e["body"]["record"]["seat"] for e in events if e["kind"] == "seat.returned"}
        returned.update(name for (role, name) in self.recovered if role == "seat")
        if retry := self.opened.get("ballot_retry"):
            returned.update(retry["carried"])
        for event in events:
            if event["kind"] == "owner.decided" and "applied_sources" in event["body"]:
                return set(event["body"]["applied_sources"]["review_seats"]) <= returned
        agenda = next((e["body"] for e in events if e["kind"] == "facilitator.returned"), None)
        if self.decision_method == "facilitated" and agenda and agenda["status"] != "published":
            return not returned
        roster = {s["name"] for s in active_seats(self.decision_method, len(self.seals) + 1, self.opened["pinned_seats"])}
        return returned == roster and (
            not self.seals
            or not self.opened["pinned_facilitator"]
            or agenda is not None or ("facilitator", None) in self.recovered
        )

    def settled_routes(self, *, current_round_only: bool = False) -> tuple[set[str], bool]:
        """Find routes whose already recorded work will cover the continuation."""
        current = (self.active_boundary() or {}).get("round", len(self.seals) + 1)
        final = self.opened["round_limit"] if self.automatic and not current_round_only else current
        later_voters = {
            seat["name"] for number in range(current + 1, final + 1)
            for seat in active_seats(self.decision_method, number, self.opened["pinned_seats"])
        }
        events = self.eligible_events()
        settled = {
            event["body"]["record"]["seat"] for event in events
            if event["kind"] in {"seat.returned", "seat.carried"} and event["body"]["round"] == current
        }
        settled.update(name for role, name in self.recovered if role == "seat")
        facilitator = (current_round_only and current == 1) or (
            final == current and (("facilitator", None) in self.recovered or any(
                event["kind"] == "facilitator.returned" and event["body"]["for_round"] == current for event in events
            ))
        )
        return settled - later_voters, facilitator

    def needs_no_provider(self) -> bool:
        if not self.ready_to_seal():
            return False
        if not self.automatic:
            return True
        number = len(self.seals) + 1
        if number == self.opened["round_limit"]:
            return True
        if self.recovered:
            return False
        records = [e["body"]["record"] for e in self.eligible_events() if e["kind"] == "seat.returned"]
        if self.decision_method:
            return method_failure(self.decision_method, number, records, None) is not None
        generation = self.opened.get("generation_policy") or {}
        if generation.get("stop_on_transport_failure") and all_seat_connections_failed(records):
            return True
        if (stable := generation.get("stop_after_stable_rounds")) and self.seals and not (
            self.opened.get("pinned_facilitator")
            or any(event["kind"] in {"owner.decided", "owner.pause_resolved"} for event in self.pending_events())
        ):
            history = [event["body"]["decision"] for event in self.seals]
            # With the same brief and quorum, the same ordered votes and identities
            # yield the same outcome. No provider is needed to seal these ballots.
            return stable_round_evidence([*history, {**history[-1], "seats": records}], stable) is not None
        return False

    def unconfirmed(self, *, include_replayable=False) -> list[dict]:
        pending = {}
        for event in self.pending_events():
            kind, body = event["kind"], event["body"]
            if kind in {"seat.started", "facilitator.started"}:
                role = kind.partition(".")[0]
                key = (role, body.get("seat"))
                pending[key] = {
                    "role": role,
                    "seat": body.get("seat"),
                    "started_seq": event["seq"],
                    "attempt": body.get("attempt", 1),
                }
            elif kind == "seat.returned":
                pending.pop(("seat", body["record"]["seat"]), None)
            elif kind == "facilitator.returned":
                pending.pop(("facilitator", None), None)
            elif kind in {"owner.retry_authorized", "owner.pause_resolved", QUEUE_RECOVERY}:
                for item in body["requests"]:
                    key = (item["role"], item["seat"])
                    if kind == QUEUE_RECOVERY and pending.get(key) != item:
                        raise ValueError("Queue recovery does not match a pending council request")
                    pending.pop(key, None)
        return [item for key, item in pending.items()
                if (include_replayable or item["started_seq"] not in self.replayable_phase_roots)
                and (key not in self.recovered or self.recovered[key].start["seq"] != item["started_seq"])]

    def waiting_for_budget(self, pending: list[dict]) -> list[dict]:
        from wairu.sessions.spending import valid_budget_denial

        starts = {item["started_seq"]: item for item in pending}
        waiting = {}
        for event in self.pending_events():
            if event["kind"] != REQUEST_BUDGET_WAIT:
                continue
            body = event["body"]
            if (not self.workflow_owned or body.keys() != {"started_seq", "denial"}
                    or type(sequence := body["started_seq"]) is not int or not 1 < sequence < event["seq"]
                    or not valid_budget_denial(body["denial"]) or body["denial"]["scope"] != "workspace"):
                raise ValueError("Invalid Council request budget wait")
            if sequence in starts:
                waiting[sequence] = {**starts[sequence], "denial": body["denial"]}
        return list(waiting.values())

    def parallel_budget_waiters(self, pending: list[dict] | None = None) -> set[str]:
        """Identify deferred voters when no other request outcome is unresolved."""
        if not self.workflow_owned or self.ordered or self.undispatched_retry:
            return set()
        if pending is None:
            pending = self.unconfirmed()
        waiting = self.waiting_for_budget(pending)
        if len(waiting) != len(pending) or any(row["role"] != "seat" for row in waiting):
            return set()
        return {row["seat"] for row in waiting}

    @property
    def undispatched_retry(self) -> dict | None:
        last = self.events[-1]
        body = last["body"]
        if last["kind"] == "owner.retry_authorized" and body.get("selected_request"):
            return {"through_seq": body["through_seq"], "request": body["requests"][0],
                    **({"http_read_timeout": body["http_read_timeout"]} if "http_read_timeout" in body else {})}
        return None

    def retry_participant(self, started_seq: int) -> tuple[str, str | None]:
        """Identify the saved route to open before retry authorization is checked."""
        for event in self.pending_events():
            if event["seq"] != started_seq:
                continue
            kind, body = event["kind"], event["body"]
            if kind == "seat.started" or (kind == "seat.phase_started" and body.get("budget_owner")):
                return "seat", body["seat"]
            if kind == "facilitator.started":
                return "facilitator", None
            break
        raise ValueError(f"Request #{started_seq} is not unconfirmed at this cursor")

    def unadmitted_workflow_retry(self, *, cursor=None) -> dict | None:
        """Recover the exact selected replacement on either side of its start receipt."""
        if not self.workflow_owned or self.writer is None:
            return None
        from wairu.sessions.openrouter_recovery import COUNCIL_PHASE_RETRY, council_phase_history
        from wairu.sessions.spending import BudgetLedger
        from wairu.sessions.workflow_council_binding import (
            require_council_open, unreserved_council_request_in, workflow_phase_request,
        )

        writer, opened = self.writer, self.opened
        events = self.eligible_events()
        requests = self.unconfirmed(include_replayable=True)
        pending = {(row["role"], row["seat"]): row for row in requests
                   if row["started_seq"] not in self.replayable_phase_roots}
        phase_roots = {row["started_seq"]: row for row in requests if row["role"] == "seat"}
        starts = {event["seq"]: event for event in events}
        returned = [event["body"] for event in events if event["kind"] == "seat.phase_returned"]
        finished_phases = {(body["started_seq"], body["model_call"], body.get("phase_attempt", 1)) for body in returned}
        with writer.journal.transaction() as db:
            db.execute("BEGIN")
            for event in reversed(events):
                authorization = event["body"]
                if event["kind"] == COUNCIL_PHASE_RETRY:
                    if cursor is not None and authorization["through_seq"] != cursor:
                        continue
                    root_request = phase_roots.get(authorization["started_seq"])
                    if root_request is None:
                        continue
                    phases, outstanding = council_phase_history(events, starts[root_request["started_seq"]])
                    result = {
                        "through_seq": authorization["through_seq"],
                        "request": workflow_phase_request(root_request, starts[authorization["retry_of"]]),
                    }
                    if outstanding is not None and outstanding["seq"] == event["seq"]:
                        require_council_open(db, writer, opened["workflow"], opened)
                        return result
                    candidate = phases[-1]
                    if candidate["body"].get("retry_of") != authorization["retry_of"]:
                        continue
                    if (root_request["started_seq"], authorization["model_call"],
                            authorization["phase_attempt"]) in finished_phases:
                        continue
                    ledger = BudgetLedger(writer.journal, writer.workspace)
                    if ledger.has_owner_attempts(db, opened["budget_id"], candidate["body"]["budget_owner"]):
                        continue
                    require_council_open(db, writer, opened["workflow"], opened)
                    return {**result, "replacement": root_request, "replacement_phase_seq": candidate["seq"]}
                if (event["kind"] != "owner.retry_authorized" or not authorization.get("selected_request")
                        or (cursor is not None and authorization["through_seq"] != cursor)):
                    continue
                [request] = authorization["requests"]
                if event["seq"] == self.events[-1]["seq"]:
                    return self.undispatched_retry
                replacement = pending.get((request["role"], request["seat"]))
                if (replacement is None or replacement["started_seq"] <= event["seq"]
                        or replacement["attempt"] != request["attempt"] + 1):
                    continue
                require_council_open(db, writer, opened["workflow"], opened)
                if unreserved_council_request_in(db, writer, opened["budget_id"],
                                                 starts[replacement["started_seq"]], replacement):
                    return {"through_seq": authorization["through_seq"], "request": request, "replacement": replacement}
        return None

    def read_timeout_starts(self, requests):
        from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in

        starts = {item["started_seq"] for item in requests if item["role"] == "seat"}
        if not starts or self.writer is None:
            return set()
        with self.writer.journal.transaction() as db:
            outcomes = provider_outcomes_for_turn_in(
                db, self.council_id, council=True, after_attempt=min(starts) - 1,
            )
        return {start for start in starts if outcomes.get(start, {}).get("failure") == READ_TRANSPORT_TIMEOUT}

    def attempt_numbers(self) -> dict[tuple[str, str | None], int]:
        numbers = {}
        redirect = self.live_redirect
        for event in self.pending_events():
            kind, body = event["kind"], event["body"]
            if kind in {"owner.retry_authorized", "owner.pause_resolved", QUEUE_RECOVERY}:
                for item in event["body"]["requests"]:
                    numbers[(item["role"], item["seat"])] = item["attempt"] + 1
            elif self.live and kind in {"seat.started", "seat.returned", "facilitator.started", "facilitator.returned"}:
                if "late_at" in body or (redirect and event["seq"] < redirect["seq"]):
                    role = kind.partition(".")[0]
                    key = (role, body.get("record", body).get("seat"))
                    numbers[key] = max(numbers.get(key, 1), body["attempt"] + 1)
        return numbers

    async def recover_queued(self, writer: JournalWriter, *, before_dispatch=None) -> None:
        """Retire proved unsent starts while the successor holds the Council lease."""
        pending = self.unconfirmed()
        if not pending:
            return
        ordinals = {row["seat"]: number for number, row in enumerate(self.opened["roster"], 1)}
        members = {row["started_seq"]: (
            len(ordinals) + 1 if row["role"] == "facilitator" else ordinals[row["seat"]]
        ) for row in pending}

        def eligible(db):
            if before_dispatch is not None:
                return before_dispatch(db, pending)
            return queued_requests_before_dispatch_in(db, writer.workspace, writer.id, members)

        def observe():
            with writer.journal.transaction() as db:
                return eligible(db)

        proved = await asyncio.to_thread(observe)
        if not proved:
            return
        boundary = self.active_boundary() or {"round": len(self.seals) + 1, "brief_revision": 1}
        body = {"round": boundary["round"], "brief_revision": boundary["brief_revision"], "through_seq": writer.tail,
                "requests": [row for row in pending if row["started_seq"] in proved]}
        if before_dispatch is not None:
            body["proof"] = "no_reservation"

        def confirm(db):
            if not proved <= eligible(db):
                raise JournalConflict("Council queue recovery evidence changed")

        at = await writer.record(f"recover-queue-{writer.tail}", QUEUE_RECOVERY, body, before_insert=confirm)
        self.events.append({"kind": QUEUE_RECOVERY, "body": body, "seq": at})

    async def authorize_retry(
        self, writer: JournalWriter, intent: dict | None, cursor: int | None, request: int | None = None,
        *, http_read_timeout: int | None = None,
    ) -> tuple[str, str | None] | None:
        from wairu.sessions.openrouter_recovery import COUNCIL_PHASE_RETRY, council_phase_retry

        pending = self.unconfirmed()
        if cursor is None:
            if (self.undispatched_retry or {}).get("http_read_timeout"):
                raise ValueError("Resume the recorded read timeout retry with its original cursor and selected request")
            if request is not None:
                raise ValueError("--retry-request requires --retry-unknown-at")
            if pending:
                raise ValueError(
                    "A council request has an unconfirmed outcome. Inspect it, then explicitly authorize --retry-unknown-at with the current journal cursor."
                )
            return
        if self.workflow_owned and request is None:
            raise ValueError("Choose one pending workflow Council request")
        if intent is not None:
            accepted = self.command_event(intent["operation"])
            if not accepted or accepted["kind"] != "owner.decided":
                raise ValueError("Retry requires the original accepted pass or redirect command")
        for event in self.pending_events():
            if event["kind"] == COUNCIL_PHASE_RETRY and event["body"]["through_seq"] == cursor:
                if event["body"]["retry_of"] != request:
                    raise ValueError("Stale phase retry cursor. Inspect the current outcome before retrying.")
                if event["seq"] != writer.tail and not await asyncio.to_thread(
                    self.unadmitted_workflow_retry, cursor=cursor,
                ):
                    raise ValueError("Stale phase retry cursor. Inspect the current outcome before retrying.")
                self.replayable_phase_roots.add(event["body"]["started_seq"])
                return "seat", event["body"]["seat"]
            if event["kind"] == "owner.retry_authorized" and event["body"]["through_seq"] == cursor:
                if event["body"].get("selected_request") != request:
                    raise ValueError("Retry selection changed. Inspect the new cursor.")
                if http_read_timeout is not None and event["body"].get("http_read_timeout") != http_read_timeout:
                    raise ValueError("Retry read timeout changed. Use the timeout from the recorded retry.")
                if request is not None:
                    if event["seq"] != writer.tail and not await asyncio.to_thread(
                        self.unadmitted_workflow_retry, cursor=cursor,
                    ):
                        raise ValueError("Stale retry cursor. Inspect the current outcome before retrying.")
                    selected = event["body"]["requests"][0]
                    return selected["role"], selected["seat"]
                if pending:
                    raise ValueError(
                        "A later dispatch has an unconfirmed outcome. Inspect the new cursor."
                    )
                return
        if cursor != writer.tail or not pending:
            raise ValueError("Stale retry cursor or no unconfirmed requests")
        if http_read_timeout is not None and (
            type(http_read_timeout) is not int or not 0 < http_read_timeout <= 2**31 - 1
            or not (self.opened.get("generation_policy") or {}).get("hold_read_timeouts")
            or request is None
            or request not in await asyncio.to_thread(self.read_timeout_starts, pending)
        ):
            raise ValueError("A retry read timeout requires a selected seat with a recorded provider read timeout")
        if request is not None:
            phase = await asyncio.to_thread(
                council_phase_retry, self, pending, request, cursor,
            )
            if phase:
                before_insert = None
                if self.workflow_owned:
                    from wairu.sessions.workflow_council_binding import (
                        require_workflow_council_retry, workflow_phase_request,
                    )

                    selected = next(row for row in self.eligible_events() if row["seq"] == request)
                    root = next(item for item in pending if item["started_seq"] == phase["started_seq"])
                    before_insert = partial(
                        require_workflow_council_retry, writer=writer, opened=self.opened, cursor=cursor,
                        request=workflow_phase_request(root, selected),
                    )
                at = await writer.record(f"retry-phase-{cursor}", COUNCIL_PHASE_RETRY, phase, before_insert=before_insert)
                self.events.append({"kind": COUNCIL_PHASE_RETRY, "body": phase, "seq": at})
                self.replayable_phase_roots.add(phase["started_seq"])
                return "seat", phase["seat"]
            pending = [item for item in pending if item["started_seq"] == request]
            if not pending:
                raise ValueError(f"Request #{request} is not unconfirmed at this cursor")
        body = {
            "operation": intent["operation"] if intent else None,
            "through_seq": cursor,
            "requests": pending,
            "round": len(self.seals) + 1,
            "brief_revision": intent["brief_revision"] + int(intent["action"] == "redirect")
            if intent
            else 1,
        }
        if request is not None:
            body["selected_request"] = request
        if http_read_timeout is not None:
            body["http_read_timeout"] = http_read_timeout
        if active := self.active_boundary():
            body.update(round=active["round"], brief_revision=active["brief_revision"])

        def check_workflow_retry(db):
            from wairu.sessions.workflow_council_binding import require_workflow_council_retry

            require_workflow_council_retry(db, writer, self.opened, cursor, pending[0])

        await writer.record(
            f"retry-{cursor}", "owner.retry_authorized", body,
            before_insert=check_workflow_retry if self.workflow_owned else None,
        )
        self.events.append({"kind": "owner.retry_authorized", "body": body, "seq": writer.tail})
        if request is not None:
            return pending[0]["role"], pending[0]["seat"]
        return None
