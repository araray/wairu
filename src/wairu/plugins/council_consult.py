"""Session-local tool access to an owner-admitted private Council."""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from threading import Lock
from time import monotonic
from typing import Any
from uuid import uuid4

from wairu.plugins.base import ToolDefinition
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
        for value, minimum in (
            (self.max_calls, 1), (self.question_chars, 1), (self.max_options, 2),
            (self.option_chars, 1), (self.max_findings, 0), (self.finding_chars, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError("Invalid Council consultation limit.")


CouncilConsult = Callable[[CouncilConsultAdmission, str, tuple[str, ...]], Awaitable[dict]]
RecordedCouncilConsult = Callable[
    [CouncilConsultAdmission, str, tuple[str, ...], dict, Callable[[], bool]], Awaitable[dict]
]


class LocalCouncilConsult:
    """Expose a decision consultation to the tool dispatcher for one admission.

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
            scope = asdict(admission)
            scope.pop("expires_at")
            return {"activation": self.activation_id, **scope,
                    **({"launch": deepcopy(self._recorded_launch)} if self._recorded_launch is not None else {})}

    @classmethod
    def recovery_catalog(cls, scope):
        """Reproduce the original tool schema for replay without granting new calls."""
        from wairu.sessions.private_council import admission_from_scope

        admission = admission_from_scope(scope)
        source = cls(session_id=admission.session_id, admission=admission, consult=None)
        source._activation_id = scope["activation"]
        source._recovery_only = True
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

    def review_arguments(self, arguments: dict[str, Any]) -> dict:
        """Show the owner the exact brief and the bound spending scope."""
        with self._lock:
            if (admission := self._live_admission()) is None or len(self._requests) >= admission.max_calls:
                raise ValueError("No live Council consultation is available for this session.")
            question, options = _parse_arguments(arguments, admission)
            if contract_digest({"question": question, "options": sorted(options)}) in self._requests:
                raise ValueError("This consultation already used its admitted request.")
            return {"question": question, "options": list(options), "budget": admission.budget_id,
                    "roster": admission.roster_sha256}

    def get_tool_definitions(self) -> list[ToolDefinition]:
        with self._lock:
            admission = self._admission if self._recovery_only else self._live_admission()
            if admission is None or self._in_flight or len(self._requests) >= admission.max_calls:
                return []
        return [ToolDefinition(
            name=COUNCIL_CONSULT_TOOL,
            description=(
                "Consult the owner-selected Council privately for an advisory decision. "
                "Provide a focused question with any essential evidence in its text and at least "
                "two distinct options. Each consultation uses the admission's model budget."
            ),
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["question", "options"],
                "properties": {
                    "question": {"type": "string", "minLength": 1, "maxLength": admission.question_chars},
                    "options": {
                        "type": "array", "minItems": 2, "maxItems": admission.max_options, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1, "maxLength": admission.option_chars},
                    },
                },
            },
            handler=self._invoke,
            requires_approval=not admission.automatic,
            risk_level="high",
        )]

    async def _invoke(self, question: str, options: list[str]) -> dict:
        return await self.execute(COUNCIL_CONSULT_TOOL, {"question": question, "options": options})

    async def execute(self, tool_name: str, arguments: dict[str, Any], *, effect=None) -> dict:
        if tool_name != COUNCIL_CONSULT_TOOL:
            raise LookupError("Unknown Council consultation tool.")
        with self._lock:
            admission = self._live_admission()
            if admission is None or len(self._requests) >= admission.max_calls:
                raise LookupError("No live Council consultation is available for this session.")
            if self._in_flight:
                raise RuntimeError("A Council consultation is already in progress.")
            if effect is not None and (not self._recorded_consult or effect["activation"] != self.activation_id):
                raise ValueError("The private Council invocation differs from its admitted activation.")
            question, options = _parse_arguments(arguments, admission)
            fingerprint = contract_digest({"question": question, "options": sorted(options)})
            if fingerprint in self._requests:
                raise RuntimeError("This consultation already started under the current admission.")
            # Once dispatch begins, failure or cancellation cannot refund this
            # call slot. The provider could already have accepted the request.
            self._requests.add(fingerprint)
            self._in_flight = True
        try:
            if effect is not None:
                return await self._recorded_consult(admission, question, options, effect, self._can_publish)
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


def _request_text(value: Any, limit: int) -> str:
    if not isinstance(value, str) or len(value) > limit or not value.strip():
        raise ValueError("Council question and options must be nonempty text within the admitted limits.")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError("Council question and options must be valid UTF-8.") from None
    if redact_known_secrets(value) != value:
        raise ValueError("Remove credentials from the Council question and options.")
    return value.strip()


def _parse_arguments(arguments: dict, admission: CouncilConsultAdmission) -> tuple[str, tuple[str, ...]]:
    if not isinstance(arguments, dict) or arguments.keys() != {"question", "options"}:
        raise ValueError("The Council consultation accepts only a question and options.")
    choices = arguments["options"]
    if not isinstance(choices, list) or not 2 <= len(choices) <= admission.max_options:
        raise ValueError("Choose at least two Council options within the admitted limits.")
    question = _request_text(arguments["question"], admission.question_chars)
    options = tuple(_request_text(value, admission.option_chars) for value in choices)
    if len(options) != len(set(options)):
        raise ValueError("Council options must be distinct.")
    return question, options


def _consultation_result(report: dict, options: tuple[str, ...], admission: CouncilConsultAdmission) -> dict:
    council_id = report.get("council_id") if isinstance(report, dict) else None
    if not isinstance(council_id, str) or not _COUNCIL_ID.fullmatch(council_id):
        raise ValueError("Council service did not return a recorded consultation ID.")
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
