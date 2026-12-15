"""Project council journal relationships without returning the brief or ballots."""

from __future__ import annotations

from wairu.sessions.council_memo import (
    COMPLETION_ISSUES,
    recorded_citation_entry_corrections,
    recorded_citation_offset_corrections,
    recorded_context_rejection,
    recorded_context_refit,
    recorded_tokenizer_preflight,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.recorded_provider import valid_provider_summary
from wairu.sessions.trace import _COUNCIL_KINDS, _COUNCIL_STATUSES

COUNCIL_LABELS = {
    "council.opened": "Council admitted",
    "owner.decided": "Owner decision recorded",
    "owner.paused": "Council paused",
    "owner.pause_resolved": "Owner resolved pause",
    "owner.retry_authorized": "Owner authorized retry",
    "owner.phase_retry_authorized": "Owner authorized phase retry",
    "owner.queue_recovered": "Recovered unsent requests",
    "seat.started": "Seat request started",
    "seat.returned": "Seat result recorded",
    "seat.phase_started": "Seat model phase started",
    "seat.phase_returned": "Seat model phase returned",
    "seat.carried": "Seat carried from prior seal",
    "facilitator.started": "Facilitator request started",
    "facilitator.returned": "Facilitator result recorded",
    "round.sealed": "Round sealed",
    "council.closed": "Council closed",
}
_PARTICIPANTS = {"seat.started", "seat.returned", "seat.carried", "facilitator.started", "facilitator.returned"}
_STARTS = {"seat.started", "facilitator.started"}
_PHASE_EVENTS = {"seat.phase_started", "seat.phase_returned"}
_ACTIONS = {"pass", "continue", "redirect", "refresh", "end"}
_MARK_FIELDS = ("round", "brief_revision", "attempt", "ordinal", "status", "late_at")


def council_mark(row):
    if row["kind"] not in _COUNCIL_KINDS:
        return None
    return {key: row[key] for key in ("kind", "journal_seq", *_MARK_FIELDS, "phase", "model_call") if key in row}


def _positive(value):
    return type(value) is int and value > 0


def _scope(row):
    scope = (row.get("round"), row.get("brief_revision"), row.get("participant"),
             row.get("ordinal", row.get("seat")), row.get("attempt"))
    return (*scope, row["phase_sequence"]) if "phase_sequence" in row else scope


def council_route_scope(route):
    return _scope(route)


class CouncilTimeline:
    def __init__(self):
        self.entries = {}
        self.roster = {}
        self.starts = {}
        self.phase_starts = {}
        self.managed_seats = set()
        self.managed_facilitator = False
        self.results = {}
        self.late_results = {}
        self.owner_boundaries = {}
        self.retries = {}

    def accept(self, sequence, kind, body):
        entry = {"sequence": sequence, "kind": kind}
        if kind == "council.opened":
            self.roster = {
                member["seat"]: i for i, member in enumerate(body.get("roster", ()), 1)
                if isinstance(member, dict) and isinstance(member.get("seat"), str)
            }
            entry["seats"] = len(self.roster)
            self.managed_seats = {
                seat["name"] for seat in body.get("pinned_seats", ())
                if isinstance(seat, dict) and isinstance(seat.get("name"), str) and seat.get("openrouter_quote")
            }
            facilitator = body.get("pinned_facilitator")
            self.managed_facilitator = isinstance(facilitator, dict) and bool(facilitator.get("openrouter_quote"))
            if body.get("order") in ("fixed", "facilitator"):
                entry["order"] = body["order"]
            if body.get("knowledge") == "latest":
                entry["knowledge"] = "latest"
        for key, value in (("round", body.get("round", body.get("for_round"))),
                           ("brief_revision", body.get("brief_revision"))):
            if _positive(value):
                entry[key] = value
        if kind in _PARTICIPANTS:
            self._participant(entry, body)
        elif kind in _PHASE_EVENTS:
            entry.update(participant="seat", ordinal=self.roster.get(body["seat"]),
                         attempt=body.get("attempt", 1), phase=body["phase"], model_call=body["model_call"])
            if "phase_attempt" in body:
                entry.update(phase_attempt=body["phase_attempt"], retry_of=body["retry_of"])
            if (body["phase"] == "council.ballot" and isinstance(fit := body.get("advice_context"), dict)
                    and fit.keys() == {"original_bytes", "retained_bytes"}
                    and _positive(fit["original_bytes"]) and type(fit["retained_bytes"]) is int
                    and 0 <= fit["retained_bytes"] < fit["original_bytes"]):
                entry["advice_context"] = fit
            key = (body["started_seq"], body["model_call"], body.get("phase_attempt", 1))
            if kind == "seat.phase_started":
                entry["phase_sequence"] = sequence
                self.phase_starts[key] = entry
            elif start := self.phase_starts.get(key):
                entry["start_sequence"] = start["sequence"]
                start["return_sequence"] = sequence
            if body.get("status") in _COUNCIL_STATUSES:
                entry["outcome"] = body["status"]
            if "late_at" in body:
                entry["late_at"] = body["late_at"]
        elif kind == "owner.phase_retry_authorized":
            entry.update(ordinal=self.roster.get(body["seat"]), model_call=body["model_call"],
                         phase_attempt=body["phase_attempt"], retry_of=body["retry_of"])
        elif kind in {"owner.decided", "owner.paused", "owner.pause_resolved", "owner.retry_authorized",
                      "owner.queue_recovered", "council.closed"}:
            self._control(entry, body)
        elif kind == "round.sealed":
            self._seal(entry, body)
        self.entries[sequence] = entry

    def _participant(self, entry, body):
        kind, sequence = entry["kind"], entry["sequence"]
        role, phase = kind.split(".")
        record = body.get("record", body)
        if not isinstance(record, dict):
            return
        entry.update(participant=role, brief_revision=entry.get("brief_revision", 1))
        name = record.get("seat")
        if role == "seat" and isinstance(name, str) and (ordinal := self.roster.get(name)) is not None:
            entry["ordinal"] = ordinal
        if isinstance(status := record.get("status"), str) and status in _COUNCIL_STATUSES:
            entry["outcome"] = status
        if phase != "carried":
            attempt = body.get("attempt", 1)
            if _positive(attempt):
                entry["attempt"] = attempt
        scope = _scope(entry)
        if phase == "started":
            if body.get("budget_owner") and (name in self.managed_seats if role == "seat" else self.managed_facilitator):
                entry["managed_accounting"] = True
            if role == "facilitator" and "round" in entry:
                source_round = body.get("source_round")
                seal = self._prior(body.get("source_seal_sequence"), "round.sealed")
                if seal and _positive(source_round) and seal.get("round") == source_round == entry["round"] - 1:
                    entry["source_seal_sequence"] = seal["sequence"]
            if role == "seat" and "ordinal" in entry:
                voting_order = list(self.roster.values())
                if "voting_order_sequence" in body:
                    order = self._prior(body["voting_order_sequence"], "facilitator.returned")
                    if order and _scope(order)[:2] == scope[:2] and "voting_order" in order:
                        voting_order = order["voting_order"]
                        entry["voting_order_sequence"] = order["sequence"]
                    else:
                        voting_order = []
                if "peer_ballots" in body:
                    entry["peer_ballots"] = self._earlier_ballots(entry, body["peer_ballots"], voting_order)
            if boundary := self.owner_boundaries.get(scope[:2]):
                entry["owner_boundary_sequence"] = boundary
            if retry := self.retries.get(scope):
                at, prior = retry
                key = "queue_recovery_sequence" if self.entries[at]["kind"] == "owner.queue_recovered" else "retry_sequence"
                entry[key], entry["prior_start_sequence"] = at, prior
                if (timeout := self.entries[at].get("http_read_timeout")) is not None and body.get("http_read_timeout") == timeout:
                    entry["http_read_timeout"] = timeout
            self.starts[scope] = sequence
            return
        if phase == "returned" and (start := self.starts.get(scope)) is not None:
            entry["start_sequence"] = start
            self.entries[start]["return_sequence"] = sequence
        if phase == "returned":
            if record.get("completion_recovered") is True:
                entry["completion_recovered"] = True
            recovered = []
            phases = record.get("engine_phases")
            for receipt in phases if isinstance(phases, list) else ():
                if not isinstance(receipt, dict) or receipt.get("completion_recovered") is not True:
                    continue
                number, retry_attempt = receipt.get("model_call"), receipt.get("phase_attempt", 1)
                if not _positive(number) or not _positive(retry_attempt):
                    continue
                key = (entry.get("start_sequence"), number, retry_attempt)
                if start_phase := self.phase_starts.get(key):
                    recovered.append({"phase": start_phase["phase"], "sequence": start_phase["sequence"]})
            if recovered:
                entry["recovered_engine_phases"] = recovered
            if rejection := recorded_context_rejection(record):
                entry["preflight_context_rejection"] = rejection
            if refit := recorded_context_refit(record):
                entry["context_refit"] = refit
            if tokenizer := recorded_tokenizer_preflight(record):
                entry["tokenizer_preflight"] = tokenizer
            if valid_provider_summary(diagnostics := record.get("provider_diagnostics")):
                entry["provider_diagnostics"] = diagnostics
            if (finish := record.get("finish_reason")) in ("stop", "length"):
                entry["finish_reason"] = finish
            if isinstance(issue := record.get("completion_issue"), str) and issue in COMPLETION_ISSUES:
                entry["completion_issue"] = issue
            if corrections := recorded_citation_offset_corrections(record):
                entry["citation_offsets_corrected"] = len(corrections)
            if corrections := recorded_citation_entry_corrections(record):
                entry["citation_entries_corrected"] = len(corrections)
        if phase == "carried":
            carried = record.get("carried_from") or {}
            if origin := carried.get("council_id"):
                entry.update(source_council=origin, source_seal_sequence=carried["seal_seq"])
            else:
                prior = self._prior(carried.get("seal_seq"), "round.sealed")
                if prior and prior.get("round") == carried.get("round"):
                    entry["source_seal_sequence"] = prior["sequence"]
        if "late_at" in body:
            pause = self._prior(body["late_at"], "owner.paused")
            if pause and (pause.get("round"), pause.get("brief_revision")) == scope[:2]:
                entry["late_at"] = pause["sequence"]
                if role == "seat" and "ordinal" in entry:
                    self.late_results[sequence] = (sequence, contract_digest(record))
            return
        if role == "facilitator" and isinstance(plan := body.get("voting_order"), dict):
            names = plan.get("seats")
            if (isinstance(names, list) and len(names) == len(self.roster)
                and all(isinstance(name, str) for name in names) and self.roster.keys() == set(names)
                and plan.get("source") in ("facilitator", "roster")):
                entry["voting_order"] = [self.roster[name] for name in names]
                entry["voting_order_source"] = plan["source"]
        if role == "facilitator" or "ordinal" in entry:
            self.results[scope[:4]] = (sequence, contract_digest(record))

    def _prior(self, cursor, kind):
        row = self.entries.get(cursor) if _positive(cursor) else None
        if row and row["kind"] == kind:
            return row
        return None

    def _earlier_ballots(self, entry, ballots, voting_order):
        rows = []
        if not isinstance(ballots, list) or entry["ordinal"] not in voting_order:
            return rows
        earlier_positions = set(voting_order[:voting_order.index(entry["ordinal"])])
        for ballot in ballots:
            if not isinstance(ballot, dict) or not isinstance(ballot.get("seat"), str):
                continue
            prior = self._prior(ballot.get("return_sequence"), "seat.returned")
            position = self.roster.get(ballot.get("seat"))
            state = ballot.get("state")
            if (
                prior is not None and position == prior.get("ordinal") and position is not None
                and position in earlier_positions and _scope(prior)[:2] == _scope(entry)[:2]
                and "late_at" not in prior and state in ("included", "withheld", "no_ballot")
                and (state == "withheld" or (state == "included") == (prior.get("outcome") in ("voted", "abstained")))
            ):
                rows.append({"ordinal": position, "return_sequence": prior["sequence"], "state": state})
        return rows

    def _control(self, entry, body):
        kind, sequence = entry["kind"], entry["sequence"]
        request, boundary = body, body
        if kind == "owner.pause_resolved":
            request = body.get("request") or {}
        elif kind == "council.closed":
            request = body.get("ended_by_pause") or body.get("ended_by_owner") or body
            boundary = body.get("interrupted_round") or body
            if _positive(boundary.get("brief_revision")):
                entry["brief_revision"] = boundary["brief_revision"]
            if _positive(boundary.get("round")):
                entry["round"] = boundary["round"]
            status = body.get("status")
            if isinstance(status, str) and status in _COUNCIL_STATUSES:
                entry["outcome"] = status
        action = request.get("action")
        if isinstance(action, str) and action in _ACTIONS:
            entry["action"] = action
        if seal := self._prior(request.get("seal_seq", boundary.get("seal_seq")), "round.sealed"):
            entry["source_seal_sequence"] = seal["sequence"]
            if (kind == "owner.decided" and action in {"pass", "redirect", "refresh"}
                and "round" in seal and "brief_revision" in seal):
                entry["round"] = seal["round"] + 1
                entry["brief_revision"] = seal["brief_revision"] + int(action == "redirect")
        if pause := self._prior(request.get("pause_seq"), "owner.paused"):
            entry["pause_sequence"] = pause["sequence"]
            if kind == "owner.pause_resolved" and request.get("reuse_late_ballots") is True and action == "continue":
                reused = []
                for cursor in body.get("reused_ballot_sequences", ()):
                    vote = self._prior(cursor, "seat.returned")
                    if (vote and cursor in self.late_results and vote.get("late_at") == pause["sequence"]
                            and _scope(vote)[:2] == _scope(entry)[:2]
                            and vote.get("outcome") in {"voted", "abstained"}):
                        reused.append(cursor)
                        self.results[_scope(vote)[:4]] = self.late_results[cursor]
                entry["reused_ballot_sequences"] = reused
        if resolution := self._prior(body.get("resume_seq"), "owner.pause_resolved"):
            entry["previous_resolution_sequence"] = resolution["sequence"]
        if kind in {"owner.decided", "owner.pause_resolved"}:
            self.owner_boundaries[(entry.get("round"), entry.get("brief_revision"))] = sequence
        if kind in {"owner.retry_authorized", "owner.pause_resolved", "owner.queue_recovered"}:
            if kind == "owner.queue_recovered" and body.get("proof") == "no_reservation":
                entry["proof"] = "no_reservation"
            if kind == "owner.retry_authorized" and _positive(timeout := body.get("http_read_timeout")):
                entry["http_read_timeout"] = timeout
            for pending in body.get("requests", ()):
                self._authorize(entry, pending)

    def _authorize(self, entry, request):
        if not isinstance(request, dict):
            return
        role = request.get("role")
        if role not in ("seat", "facilitator"):
            return
        start = self._prior(request.get("started_seq"), f"{role}.started")
        if start is None:
            return
        name = request.get("seat")
        ordinal, attempt = self.roster.get(name) if isinstance(name, str) else None, request.get("attempt")
        if not _positive(attempt) or _scope(start)[2:] != (role, ordinal, attempt):
            return
        pause = self.entries.get(entry.get("pause_sequence"), entry)
        if (start.get("round"), start.get("brief_revision")) != (entry.get("round"), pause.get("brief_revision")):
            return
        original, authorization = start["sequence"], entry["sequence"]
        if entry["kind"] == "owner.queue_recovered":
            entry.setdefault("recovered_starts", []).append(original)
            start["queued_recovered_at"] = authorization
        else:
            entry.setdefault("authorized_starts", []).append(original)
            start["retry_authorized_sequence"] = authorization
        scope = (entry.get("round"), entry.get("brief_revision"), role, ordinal, attempt + 1)
        self.retries[scope] = (authorization, original)

    def _seal(self, entry, body):
        decision = body.get("decision") or {}
        revision = entry.get("brief_revision", decision.get("brief_revision", 1))
        if not _positive(revision):
            return
        entry["brief_revision"] = revision
        outcomes = []
        for record in decision.get("seats", ()):
            if not isinstance(record, dict) or not isinstance(record.get("seat"), str):
                continue
            key = (entry.get("round"), revision, "seat", self.roster.get(record["seat"]))
            prior = self.results.get(key)
            if prior is not None and prior[1] == contract_digest(record):
                outcomes.append(prior[0])
        if "seats" in decision:
            entry["sealed_seats"] = len(decision["seats"])
            entry["sealed_seat_sequences"] = outcomes
        facilitator = self.results.get((entry.get("round"), revision, "facilitator", None))
        if facilitator is not None and facilitator[1] == contract_digest(decision.get("facilitation")):
            entry["facilitator_result_sequence"] = facilitator[0]
        status = decision.get("status")
        if isinstance(status, str) and status in _COUNCIL_STATUSES:
            entry["outcome"] = status


def verify_council_mark(entry, mark):
    if entry["kind"] != mark["kind"]:
        raise ValueError("Council receipt kind differs from the capture")
    for key in _MARK_FIELDS:
        if key in mark and (entry.get("outcome" if key == "status" else key) != mark[key]
                            or (key != "status" and not _positive(mark[key]))):
            raise ValueError("Council receipt coordinates differ from the capture")
    if mark["kind"] in _PARTICIPANTS:
        if "round" not in mark or "participant" not in entry or (entry["participant"] == "seat" and "ordinal" not in mark):
            raise ValueError("Council participant link requires a round and slot")
    if mark["kind"] in _PHASE_EVENTS and any(mark.get(key) != entry.get(key) for key in ("phase", "model_call")):
        raise ValueError("Council model phase differs from the capture")
    return _scope(entry) if mark["kind"] in _STARTS | {"seat.phase_started"} else None
