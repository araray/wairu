"""Session-local tool access to an owner-admitted private Council."""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from threading import Lock
from time import monotonic
from typing import Any
from uuid import uuid4

from wairu.plugins.base import ToolDefinition
from wairu.sessions.council_consultation import (
    CONSULTATION_SCHEMA,
    SOURCE_COVERAGE_PROJECTIONS,
    bounded_findings,
    consultation_contract,
    consultation_round,
    consultation_source_coverage,
    validate_findings,
)
from wairu.sessions.council_research import research_passage_reference, research_protocol
from wairu.sessions.journal import contract_digest
from wairu.sessions.session_redaction import redact_known_secrets

COUNCIL_CONSULT_TOOL = "agent_council"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_COUNCIL_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True)
class CouncilConsultAdmission:
    """An owner-selected Council and budget bound to one live session."""

    session_id: str
    preset_sha256: str
    roster_sha256: str
    budget_id: str
    max_calls: int
    expires_at: float
    automatic: bool = False
    question_chars: int = 4096
    max_options: int = 8
    option_chars: int = 256
    max_findings: int = 16
    finding_chars: int = 512
    mode: str = "decision"
    owner_memory: bool = False
    source_sha256: str | None = None
    source_projection: str | None = None
    retain_verified_findings: bool = False
    record_prior_findings: bool = False
    require_source_citations: bool = False
    prompt_finding_words: int = 0
    repair_finding_brace: bool | None = None
    parent_evidence_bytes: int = 0
    parent_evidence_context_lines: int = 0

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.session_id, self.budget_id)):
            raise ValueError("Council admission requires a session and spending budget.")
        if any(not isinstance(value, str) or not _DIGEST.fullmatch(value)
               for value in (self.preset_sha256, self.roster_sha256)):
            raise ValueError("Council admission requires pinned preset and roster digests.")
        if (type(self.expires_at) not in (int, float) or not math.isfinite(self.expires_at)
                or type(self.automatic) is not bool):
            raise ValueError("Council admission requires a monotonic expiry and explicit approval policy.")
        if self.mode not in ("decision", "consultation"):
            raise ValueError("Choose decision or consultation for the private Council mode.")
        if type(self.owner_memory) is not bool or (self.owner_memory and self.mode != "consultation"):
            raise ValueError("Owner persona memory needs an exploratory private consultation.")
        if self.source_sha256 is not None and (self.mode != "consultation" or not isinstance(self.source_sha256, str)
                                               or not _DIGEST.fullmatch(self.source_sha256)):
            raise ValueError("Sources need a valid private consultation grant.")
        if self.source_projection is not None and (
            self.source_projection not in SOURCE_COVERAGE_PROJECTIONS or self.source_sha256 is None
        ):
            raise ValueError("Invalid private Council source projection.")
        if type(self.retain_verified_findings) is not bool or (self.retain_verified_findings and self.source_sha256 is None):
            raise ValueError("Retaining verified Council findings requires source grants.")
        if type(self.record_prior_findings) is not bool or (self.record_prior_findings and not self.retain_verified_findings):
            raise ValueError("Recording prior Council findings requires verified finding retention.")
        if type(self.require_source_citations) is not bool or (self.require_source_citations and self.source_sha256 is None):
            raise ValueError("Required finding citations need private Council source grants.")
        if (type(self.prompt_finding_words) is not int or self.prompt_finding_words < 0
                or (self.prompt_finding_words and not self.require_source_citations)):
            raise ValueError("Prompt finding word guidance needs required source citations and a nonnegative word count.")
        if self.repair_finding_brace is not None and (
            type(self.repair_finding_brace) is not bool or self.mode != "consultation"
        ):
            raise ValueError("Finding format repair requires a boolean consultation policy.")
        if (type(self.parent_evidence_bytes) is not int or not 0 <= self.parent_evidence_bytes <= 65_536
                or type(self.parent_evidence_context_lines) is not int or self.parent_evidence_context_lines < 0
                or (self.parent_evidence_bytes and (not self.source_projection or self.owner_memory))):
            raise ValueError("Parent evidence needs a bounded source grant with findings authorized for the parent.")
        for value, minimum in (
            (self.max_calls, 1), (self.question_chars, 1), (self.max_options, 1 if self.mode == "consultation" else 2),
            (self.option_chars, 1), (self.max_findings, 0), (self.finding_chars, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError("Invalid Council consultation limit.")

    @property
    def labels_field(self) -> str:
        return "deliverables" if self.mode == "consultation" else "options"

    def scope_fields(self) -> dict:
        fields = asdict(self)
        fields.pop("expires_at")
        if self.mode == "decision":
            fields.pop("mode")
        if not self.owner_memory:
            fields.pop("owner_memory")
        if self.source_sha256 is None:
            fields.pop("source_sha256")
        if self.source_projection is None:
            fields.pop("source_projection")
        if not self.retain_verified_findings:
            fields.pop("retain_verified_findings")
        if not self.record_prior_findings:
            fields.pop("record_prior_findings")
        if not self.require_source_citations:
            fields.pop("require_source_citations")
        if not self.prompt_finding_words:
            fields.pop("prompt_finding_words")
        if self.repair_finding_brace is None:
            fields.pop("repair_finding_brace")
        if not self.parent_evidence_bytes:
            fields.pop("parent_evidence_bytes")
            fields.pop("parent_evidence_context_lines")
        return fields

    def consultation(self, labels: tuple[str, ...]) -> dict | None:
        if self.mode == "consultation":
            return consultation_contract(
                labels, self.finding_chars, self.max_findings, self.source_sha256,
                retain_verified_findings=self.retain_verified_findings,
                record_prior_findings=self.record_prior_findings,
                require_source_citations=self.require_source_citations,
                prompt_finding_words=self.prompt_finding_words,
                repair_finding_brace=self.repair_finding_brace,
            )
        return None


CouncilConsult = Callable[[CouncilConsultAdmission, str, tuple[str, ...]], Awaitable[dict]]
RecordedCouncilConsult = Callable[
    [CouncilConsultAdmission, str, tuple[str, ...], dict, Callable[[], bool]], Awaitable[dict]
]


class LocalCouncilConsult:
    """Expose a private Council to the tool dispatcher for one admission.

    The host creates one source per admission and retains it across turns. The
    dispatcher owns per-call approvals. The callback owns Council journaling and
    model spending under the pinned roster and budget. Never install this source
    in the child Council's or a Swarm worker's tool set.
    """

    name = "private-council"

    def __init__(
        self,
        *,
        session_id: str,
        admission: CouncilConsultAdmission | None,
        consult: CouncilConsult | None,
        clock: Callable[[], float] = monotonic,
        recorded_consult: RecordedCouncilConsult | None = None,
        recorded_launch: dict | None = None,
    ) -> None:
        self._session_id = session_id
        self._admission = admission
        self._consult = consult
        self._clock = clock
        self._recorded_consult = recorded_consult
        self._recorded_launch = deepcopy(recorded_launch)
        self._recovery_only = False
        self._activation_id = uuid4().hex
        self._lock = Lock()
        self._revoked = False
        self._in_flight = False
        self._requests: set[str] = set()

    @property
    def admission(self) -> CouncilConsultAdmission | None:
        return self._admission

    @property
    def activation_id(self) -> str:
        """Identity of this live grant for recorded tool policy checks."""
        return self._activation_id

    @property
    def recovery_only(self) -> bool:
        return self._recovery_only

    def recorded_scope(self) -> dict | None:
        with self._lock:
            admission = self._live_admission()
            if not self._recorded_consult or not admission or self._in_flight or len(self._requests) >= admission.max_calls:
                return None
            return {"activation": self.activation_id, **admission.scope_fields(),
                    **({"launch": deepcopy(self._recorded_launch)} if self._recorded_launch is not None else {})}

    @classmethod
    def recovery_catalog(cls, scope):
        """Reproduce the original tool schema for replay without granting new calls."""
        from wairu.sessions.private_council import admission_from_scope

        admission = admission_from_scope(scope)
        source = cls(session_id=admission.session_id, admission=admission, consult=None, recorded_launch=scope.get("launch"))
        source._activation_id = scope["activation"]
        source._recovery_only = True
        return source

    @classmethod
    def resume_recorded(cls, scope, expires_at, started_arguments, consult):
        """Restore a headless grant with the calls already admitted by its journal."""
        from wairu.sessions.private_council import admission_from_scope

        admission = replace(admission_from_scope(scope), expires_at=expires_at)
        source = cls(session_id=admission.session_id, admission=admission, consult=consult,
                     recorded_consult=consult, recorded_launch=scope.get("launch"))
        source._activation_id = scope["activation"]
        for arguments in started_arguments:
            question, options = _parse_arguments(arguments, admission)
            source._requests.add(_request_fingerprint(question, options))
        if len(source._requests) != len(started_arguments) or len(source._requests) > admission.max_calls:
            raise ValueError("The recorded Council calls exceed the original grant.")
        return source

    @property
    def remaining_calls(self) -> int:
        with self._lock:
            admission = self._live_admission()
            return admission.max_calls - len(self._requests) if admission else 0

    def revoke(self) -> None:
        """Close this source to new work and withhold unpublished results."""
        with self._lock:
            self._revoked = True

    def _live_admission(self) -> CouncilConsultAdmission | None:
        admission = self._admission
        if (self._recovery_only or self._revoked or admission is None or admission.session_id != self._session_id
                or self._clock() >= admission.expires_at):
            return None
        return admission

    def review_arguments(self, arguments: dict[str, Any], *, saved=False) -> dict:
        """Show the owner the exact brief and the bound spending scope."""
        with self._lock:
            admission = self._admission if saved and self._recovery_only else self._live_admission()
            if admission is None or len(self._requests) >= admission.max_calls:
                raise ValueError("No live Council consultation is available for this session.")
            question, options = _parse_arguments(arguments, admission)
            if _request_fingerprint(question, options) in self._requests:
                raise ValueError("This consultation already used its admitted request.")
            sources = {}
            if admission.source_sha256:
                from wairu.sessions.council_swarm_draft import (
                    MIXED_DRAFT_SCHEMA,
                    draft_passage_scope,
                )

                packet = self._recorded_launch["source_packet"]
                draft = packet.get("draft")
                fields = ("source", "start", "end") if packet["commit"] else ("source", "start", "end", "revision")

                def review_source(seat, entry_id):
                    entry = packet["entries"][entry_id]
                    if entry.get("origin") == "dialogue":
                        from wairu.sessions.council_dialogue import dialogue_reference

                        return {**dialogue_reference(entry), **{key: entry[key] for key in fields}}
                    if entry.get("origin") in ("worker_archive", "conversation_file"):
                        from wairu.sessions.council_consultation import source_range

                        return source_range(entry)
                    reads = packet.get("worker_reads", {}).get(seat, {}).get(entry_id)
                    lines = "first_line" in entry and (reads or packet["schema"] == MIXED_DRAFT_SCHEMA)
                    return {
                        **{key: entry[key] for key in fields},
                        **(research_passage_reference(entry) if entry.get("origin") == "research" else {}),
                        **(draft_passage_scope(draft, entry_id) if draft else {}),
                        **({key: entry[key] for key in ("first_line", "last_line")} if lines else {}),
                        **({"worker_reads": [
                            {key: row[key] for key in ("batch", "member", "generation", "id")} for row in reads
                        ]} if reads else {}),
                    }

                sources = {**({"source_commit": packet["commit"]} if packet["commit"] else {}), "source_grants": {
                    seat: [review_source(seat, entry) for entry in entries]
                    for seat, entries in packet["seats"].items() if entries
                }}
                if draft:
                    sources["source_draft"] = {key: value for key, value in draft.items() if key != "conversation_sha256"}
            return {"question": question, admission.labels_field: list(options), "budget": admission.budget_id,
                    "roster": admission.roster_sha256, **sources,
                    **({"require_source_citations": True} if admission.require_source_citations else {}),
                    **({"parent_evidence_bytes": admission.parent_evidence_bytes,
                        "parent_evidence_context_lines": admission.parent_evidence_context_lines}
                       if admission.parent_evidence_bytes else {}),
                    **({"findings_audience": "owner"} if admission.owner_memory else {})}

    def get_tool_definitions(self) -> list[ToolDefinition]:
        with self._lock:
            admission = self._admission if self._recovery_only else self._live_admission()
            if admission is None or self._in_flight or len(self._requests) >= admission.max_calls:
                return []
        exploration = admission.mode == "consultation"
        source_note = ""
        if admission.source_sha256:
            packet = (self._recorded_launch or {}).get("source_packet")
            if research_protocol(packet) is not None:
                source_note = " The owner has supplied scoped evidence that includes archived web passages."
            elif packet and any(entry.get("origin") == "worker_archive" for entry in packet["entries"].values()):
                source_note = " The owner has granted selected seats historical rows from confirmed Swarm reads."
            elif packet and (draft := packet.get("draft")):
                source_note = " The owner has granted selected seats the verified patch and check from a saved Swarm result."
                if draft.get("repair_base"):
                    source_note += " The comparison starts at the saved failed draft."
                if any(scope["paths"] is not None for scope in draft.get("patch_scopes", {}).values()):
                    source_note += " File grants are pinned per seat. Scope the question to the admitted evidence."
                if any("first_line" in entry for entry in packet["entries"].values()):
                    source_note += " Some seats have supporting file lines from the passing revision."
            else:
                kind = "workspace" if packet is not None and packet["commit"] is None else "committed"
                source_note = f" The owner has supplied scoped {kind} excerpts the seats can cite."
            if admission.require_source_citations:
                source_note += " Each finding requires a verified line citation. Ask for deliverables those excerpts can support."
            if admission.parent_evidence_bytes:
                source_note += " The owner authorized bounded source excerpts for evaluating cited findings."
            if packet and packet.get("worker_reads"):
                source_note += " Selected excerpts match confirmed Swarm file reads."
        return [ToolDefinition(
            name=COUNCIL_CONSULT_TOOL,
            description=(
                "Ask the owner-selected Council privately for independent findings. Supply a question and named "
                "deliverables, such as hypotheses or implementation checks. The Council consumes the admitted budget."
                if exploration else
                "Consult the owner-selected Council privately for an advisory decision. "
                "Provide a focused question with any essential evidence in its text and at least "
                "two distinct options. Each consultation uses the admission's model budget."
            ) + source_note,
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["question", admission.labels_field],
                "properties": {
                    "question": {"type": "string", "minLength": 1, "maxLength": admission.question_chars},
                    admission.labels_field: {
                        "type": "array", "minItems": 1 if exploration else 2,
                        "maxItems": admission.max_options, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1, "maxLength": admission.option_chars},
                    },
                },
            },
            handler=self._invoke,
            requires_approval=not admission.automatic,
            risk_level="high",
        )]

    async def _invoke(self, question: str, **labels) -> dict:
        return await self.execute(COUNCIL_CONSULT_TOOL, {"question": question, **labels})

    async def execute(self, tool_name: str, arguments: dict[str, Any], *, effect=None) -> dict:
        if tool_name != COUNCIL_CONSULT_TOOL:
            raise LookupError("Unknown Council consultation tool.")
        with self._lock:
            admission = self._live_admission()
            if admission is None or len(self._requests) >= admission.max_calls:
                raise LookupError("No live Council consultation is available for this session.")
            if self._in_flight:
                raise RuntimeError("A Council consultation is already in progress.")
            if admission.source_sha256 and effect is None:
                raise ValueError("A source-backed consultation requires a recorded parent turn.")
            if effect is not None and (not self._recorded_consult or effect["activation"] != self.activation_id):
                raise ValueError("The private Council invocation differs from its admitted activation.")
            question, options = _parse_arguments(arguments, admission)
            fingerprint = _request_fingerprint(question, options)
            if fingerprint in self._requests:
                raise RuntimeError("This consultation already started under the current admission.")
            # Once dispatch begins, failure or cancellation cannot refund this
            # call slot. The provider could already have accepted the request.
            self._requests.add(fingerprint)
            self._in_flight = True
        try:
            if effect is not None:
                report = await self._recorded_consult(admission, question, options, effect, self._can_publish)
                return _consultation_result(report, options, admission) if admission.owner_memory else report
            if self._consult is None:
                raise LookupError("No live Council consultation is available for this session.")
            report = await self._consult(admission, question, options)
            result = _consultation_result(report, options, admission)
            with self._lock:
                if self._live_admission() is None:
                    raise LookupError("Council consultation ended after its admission closed.")
            return result
        finally:
            with self._lock:
                self._in_flight = False

    def _can_publish(self) -> bool:
        with self._lock:
            return self._live_admission() is not None


def _request_text(value: Any, limit: int, field: str) -> str:
    if not isinstance(value, str) or len(value) > limit or not value.strip():
        raise ValueError(f"Council question and {field} must be nonempty text within the admitted limits.")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError(f"Council question and {field} must be valid UTF-8.") from None
    if redact_known_secrets(value) != value:
        raise ValueError(f"Remove credentials from the Council question and {field}.")
    return value.strip()


def _request_fingerprint(question, options):
    return contract_digest({"question": question, "options": sorted(options)})


def _parse_arguments(arguments: dict, admission: CouncilConsultAdmission) -> tuple[str, tuple[str, ...]]:
    field = admission.labels_field
    if not isinstance(arguments, dict) or arguments.keys() != {"question", field}:
        raise ValueError(f"The private Council accepts only a question and {field}.")
    choices = arguments[field]
    minimum = 1 if field == "deliverables" else 2
    if not isinstance(choices, list) or not minimum <= len(choices) <= admission.max_options:
        count = "one" if minimum == 1 else "two"
        raise ValueError(f"Choose at least {count} Council {field} within the admitted limits.")
    question = _request_text(arguments["question"], admission.question_chars, field)
    options = tuple(_request_text(value, admission.option_chars, field) for value in choices)
    if len(options) != len(set(options)):
        raise ValueError(f"Council {field} must be distinct.")
    return question, options


def _consultation_result(report: dict, options: tuple[str, ...], admission: CouncilConsultAdmission, *, source_packet=None) -> dict:
    council_id = report.get("council_id") if isinstance(report, dict) else None
    if not isinstance(council_id, str) or not _COUNCIL_ID.fullmatch(council_id):
        raise ValueError("Council service did not return a recorded consultation ID.")
    if admission.owner_memory:
        return {"council_id": council_id, "mode": admission.mode, "status": "owner_review"}
    if contract := admission.consultation(options):
        seats = report.get("seats")
        if report.get("schema") != CONSULTATION_SCHEMA or report.get("consultation") != contract or not isinstance(seats, list):
            raise ValueError("Council service did not return the admitted consultation")
        for seat in seats:
            if not isinstance(seat, dict) or not isinstance(seat.get("seat"), str) or not isinstance(seat.get("status"), str):
                raise ValueError("Council service did not return attributed seat outcomes")
            if seat["status"] == "consulted":
                grants = source_packet["seats"][seat["seat"]] if source_packet else ()
                entries = {key: source_packet["entries"][key] for key in grants}
                validate_findings(seat.get("findings"), contract, report["question"], entries)
        status = ("ended" if report.get("status") == "ended" and report.get("ended_by_pause") and not seats
                  else consultation_round(report["question"], contract, seats)["status"])
        if report.get("status") != status:
            raise ValueError("Council consultation status differs from its findings")
        projection = {"council_id": council_id, "mode": admission.mode, "status": status,
                      "deliverables": list(options)}
        if admission.source_projection:
            return projection | consultation_source_coverage(
                seats, report["rounds"], contract, source_packet, projection=admission.source_projection,
                parent_evidence_bytes=admission.parent_evidence_bytes,
                parent_evidence_context_lines=admission.parent_evidence_context_lines,
            )
        return {**projection, "role_findings": bounded_findings(seats, contract, source_packet=source_packet),
                "seat_outcomes": [{"seat": redact_known_secrets(row["seat"]), "status": row["status"]} for row in seats]}
    recommendation = report.get("recommendation")
    votes = report.get("votes")
    seats = report.get("seats")
    if ((recommendation is not None and recommendation not in options)
            or not isinstance(votes, dict) or not isinstance(seats, list)
            or any(type(votes.get(option)) is not int or not 0 <= votes[option] <= len(seats)
                   for option in options)):
        raise ValueError("Council service did not return a valid decision.")
    findings = []
    for seat in seats[:admission.max_findings]:
        if not isinstance(seat, dict):
            continue
        name = seat.get("seat")
        ballot = seat.get("ballot")
        if not isinstance(name, str) or not isinstance(ballot, dict):
            continue
        choice = ballot.get("choice")
        findings.append({
            "seat": redact_known_secrets(name)[:admission.finding_chars],
            "choice": choice if choice in options else None,
            **{
                field: redact_known_secrets(ballot[field])[:admission.finding_chars]
                for field in ("rationale", "strongest_objection", "verification")
                if isinstance(ballot.get(field), str)
            },
        })
    return {
        "council_id": council_id,
        "recommendation": recommendation,
        "votes": {option: votes[option] for option in options},
        "role_findings": findings,
    }
