"""Read live council state from the same receipts used for recovery."""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from time import sleep

from wairu.host.job_access import plain_output
from wairu.sessions.council_decision import (
    COUNCIL_STOP_TEXT, active_seats, quorum_diversity, terminal_seal, voting_support,
)
from wairu.sessions.council_memo import (
    COMPLETION_ISSUES, TOKENIZER_PREFLIGHT_ISSUES, context_refit_line, context_rejection_lines,
)
from wairu.sessions.council_review import OWNER_VERSIONS, CouncilReview
from wairu.sessions.council_trace_watch import CouncilTraceWatch
from wairu.sessions.journal import JournalWriter
from wairu.sessions.provider_failure import format_provider_failure, route_transport_diagnosis
from wairu.sessions.recorded_http import format_wire_transfer
from wairu.sessions.recorded_provider import (
    format_client_timing,
    format_dispatch_timing,
    format_provider_phase,
    format_stream_activity,
    provider_activity_fields,
    provider_outcomes_for_turn_in,
)
from wairu.sessions.spending import format_budget_denial
from wairu.sessions.swarm_scheduling import live_route_slots_in
from wairu.sessions.trace_council_timeline import COUNCIL_LABELS, CouncilTimeline


def _boundary(rows, opened, projected, review, active):
    """Choose the round whose receipts belong in this snapshot."""
    tail = rows[-1]
    last = projected.get(tail["seq"], {})
    if tail["kind"] == "council.closed" and "round" in last:
        return "closed", last["round"], last.get("brief_revision", 1)
    if review and (pause := review.pause):
        return "paused", pause["body"]["round"], pause["body"]["brief_revision"]
    if review and (boundary := review.active_boundary()):
        return "running" if active else "idle", boundary["round"], boundary["brief_revision"]
    if tail["kind"] == "round.sealed":
        if review and not review.automatic and not terminal_seal(tail["body"], opened["round_limit"]):
            return "awaiting_owner", last["round"], last["brief_revision"]
        return "sealed", last["round"], last["brief_revision"]
    boundary = next((row for row in reversed(projected.values()) if "round" in row), {})
    state = "closed" if tail["kind"] == "council.closed" else "running" if active else "idle"
    return state, boundary.get("round", 1), boundary.get("brief_revision", 1)


def _watch_provider_fields(summary):
    fields = provider_activity_fields(summary)
    if (routes := summary["routes"]) and (failure := route_transport_diagnosis(routes[-1])):
        fields["route_failure"] = failure
    return fields


def _participant_activity(entries, providers, times, number, revision, active):
    participants = {}
    reused = {seq for entry in entries.values() for seq in entry.get("reused_ballot_sequences", ())}
    for entry in entries.values():
        role, kind = entry.get("participant"), entry["kind"]
        ordinal = entry.get("ordinal")
        if (role is None or (role == "seat" and ordinal is None)
                or (entry.get("round"), entry.get("brief_revision")) != (number, revision)):
            continue
        sequence = entry["sequence"]
        if "phase" in entry:
            if current := participants.get((role, ordinal)):
                state = (
                    "never_dispatched" if current["state"] == "never_dispatched"
                    else "in_progress" if active else "unconfirmed"
                )
                current["model_phase"] = {"phase": entry["phase"], "model_call": entry["model_call"],
                                          "outcome": entry.get("outcome", state),
                                          **({"attempt": entry["phase_attempt"]} if "phase_attempt" in entry else {})}
                if kind == "seat.phase_started":
                    current.pop("status_code", None)
                    current.pop("stream_error_code", None)
                    current.pop("route_failure", None)
                    if observed := providers.get(sequence):
                        current.update(_watch_provider_fields(observed))
            continue
        row = {"state": "pending", "sequence": sequence}
        if kind.endswith(".started"):
            row["state"] = "in_progress" if active else "unconfirmed"
            row.update(start_sequence=sequence, started_at=times[sequence])
            if recovered := entry.get("queued_recovered_at"):
                row.update(state="never_dispatched", queue_recovery_sequence=recovered)
        elif kind.endswith(".returned"):
            row["state"] = "late_return" if "late_at" in entry and sequence not in reused else "returned"
            row["returned_at"] = times[sequence]
            if "late_at" in entry:
                row["pause_sequence"] = entry["late_at"]
                if sequence in reused:
                    row["reused_after_pause"] = True
            if (start := entry.get("start_sequence")) is not None:
                row.update(start_sequence=start, started_at=times[start])
        else:
            row["state"] = "carried"
            if "source_seal_sequence" in entry:
                row["source_seal_sequence"] = entry["source_seal_sequence"]
        if "attempt" in entry:
            row["attempt"] = entry["attempt"]
        start = entries.get(row.get("start_sequence"), {})
        if "prior_findings" in start:
            row["prior_findings"] = start["prior_findings"]
        row.update({key: entry[key] for key in ("outcome", "finish_reason", "completion_issue", "citation_offsets_corrected")
                    if key in entry})
        if rejection := entry.get("preflight_context_rejection"):
            row["context_rejection"] = rejection
        if refit := entry.get("context_refit"):
            row["context_refit"] = refit
        if tokenizer := entry.get("tokenizer_preflight"):
            row["tokenizer_preflight"] = tokenizer
        saved = providers.get(row.get("start_sequence"))
        if summary := entry.get("provider_diagnostics") or saved:
            row.update(_watch_provider_fields(summary))
            failure = summary.get("failure")
            local_refusal = row.get("context_rejection")
            if failure and (failure["kind"] != "context_limit" or not local_refusal):
                row["provider_failure"] = failure
            if saved is not None and summary is not saved and summary["routes"] and saved["routes"]:
                route = dict(saved["routes"][-1])
                if route.pop("http_transfers", None) and route == summary["routes"][-1]:
                    row.update(_watch_provider_fields(saved))
        participants[role, ordinal] = row
    return participants


def council_watch_snapshot(journal, workspace, council_id):
    """Return metadata for one council in the current workspace without taking its lease."""
    return read_council_watch(journal, workspace, uuid.UUID(council_id).hex)[0]


def _active_quorum(opened, events, timeline, number, revision):
    """Find the first receipt prefix that proves an ordinary, fixed-roster recommendation."""
    if not opened.get("options") or any(key in opened for key in ("decision_method", "consultation", "poll")):
        return None
    eligible = {}
    for event in events:
        kind, sequence = event["kind"], event["seq"]
        if kind not in {"seat.returned", "seat.carried"}:
            continue
        item = timeline.entries[sequence]
        if (item.get("round"), item.get("brief_revision")) != (number, revision) or "ordinal" not in item:
            continue
        proof = "start_sequence" if kind == "seat.returned" else "source_seal_sequence"
        if proof in item:
            row = event["body"]["record"]
            eligible[row["seat"]] = (sequence, row)

    quorum = opened.get("quorum") or {}
    majority = len(timeline.roster) // 2 + 1
    minimum = quorum.get("minimum_votes", majority)
    required = quorum.get("required_seats", [])
    min_routes, min_models = quorum_diversity(quorum)
    options = {text: position for position, text in enumerate(opened["options"], 1)}
    votes = defaultdict(list)
    for sequence, row in sorted(eligible.values()):
        if row["status"] != "voted" or (choice := row["ballot"]["choice"]) not in options:
            continue
        support = votes[choice]
        support.append((sequence, row))
        if len(support) < max(minimum, majority):
            continue
        counts = voting_support([vote for _, vote in support], minimum, required, quorum=quorum)
        if counts["failed_checks"]:
            continue
        return {
            "option": options[choice], "at_sequence": sequence,
            "vote_receipts": [cursor for cursor, _ in support],
            "supporting_votes": counts["votes"], "minimum_votes": minimum,
            "distinct_routes": counts["distinct_routes"], "minimum_serving_routes": min_routes,
            "distinct_model_identities": counts["distinct_model_identities"], "minimum_model_identities": min_models,
            "pending_seats": [ordinal for name, ordinal in timeline.roster.items() if name not in eligible],
        }
    return None


def _watch_quorum(opened, rows, timeline, review, state, number, revision):
    if state == "paused" or any(key in opened for key in ("decision_method", "consultation", "poll")):
        return None
    if state in {"running", "idle"}:
        return _active_quorum(opened, review.eligible_events() if review else rows, timeline, number, revision)
    if state == "closed" and rows[-1]["body"].get("recommendation") is None:
        return None
    for index in range(len(rows) - 1, 0, -1):
        event = rows[index]
        if event["kind"] != "round.sealed":
            continue
        seal = timeline.entries[event["seq"]]
        if (seal.get("round"), seal.get("brief_revision")) != (number, revision):
            continue
        prefix = rows[:index]
        eligible = CouncilReview(review.council_id, prefix).eligible_events() if review else prefix
        quorum = _active_quorum(opened, eligible, timeline, number, revision)
        if decision := event["body"].get("decision"):
            if quorum and decision.get("recommendation") != opened["options"][quorum["option"] - 1]:
                return None
        return quorum
    return None


@dataclass
class _CouncilWatchHistory:
    rows: list[dict] = field(default_factory=list)
    timeline: CouncilTimeline = field(default_factory=CouncilTimeline)
    times: dict[int, str] = field(default_factory=dict)
    review: CouncilReview | None = None

    @property
    def cursor(self) -> int:
        return self.rows[-1]["seq"] if self.rows else 0

    def update(self, stream, updates, after):
        if not after and self.rows:
            self.rows.clear()
            self.timeline = CouncilTimeline()
            self.times.clear()
            self.review = None
        if not updates:
            return
        self.rows.extend(updates)
        if self.rows[0]["kind"] != "council.opened":
            raise ValueError("Council opening receipt is unavailable")
        for row in updates:
            if row["kind"] in COUNCIL_LABELS:
                self.timeline.accept(row["seq"], row["kind"], row["body"])
                self.times[row["seq"]] = row["at"]
        if self.rows[0]["body"].get("version") in OWNER_VERSIONS:
            self.review = CouncilReview(stream, self.rows)
            for sequence, links in self.review.prior_finding_links.items():
                self.timeline.entries[sequence]["prior_findings"] = links


def read_council_watch(journal, workspace, stream, *, history=None):
    """Read one snapshot together with the receipt projection used to link its traces."""
    if history is None:
        history = _CouncilWatchHistory()
    with journal.transaction() as db:
        db.execute("BEGIN")
        header = db.execute("SELECT parent, tail FROM streams WHERE workspace=? AND category='council' AND id=?",
                            (workspace, stream)).fetchone()
        if header is None:
            raise ValueError("Unknown council in this workspace")
        writer = JournalWriter(journal, workspace, header["parent"], "council", stream)
        active = writer.claimed()
        after = history.cursor if header["tail"] >= history.cursor else 0
        updates = (
            list(journal.replay_in(db, workspace, "council", stream, after=after))
            if header["tail"] > after else []
        )
        # A snapshot can still display the last sealed round, so retain its
        # attempts together with any attempts from the open round.
        prior_seal = db.execute("""SELECT seq FROM events WHERE stream=? AND kind='round.sealed'
                                ORDER BY seq DESC LIMIT 1 OFFSET 1""", (stream,)).fetchone()
        providers = provider_outcomes_for_turn_in(
            db, stream, council=True, after_attempt=prior_seal["seq"] if prior_seal else 0,
        )
        slots = live_route_slots_in(db, workspace, stream) if active else {}
    history.update(stream, updates, after)
    rows, timeline, review = history.rows, history.timeline, history.review
    if not rows:
        raise ValueError("Council opening receipt is unavailable")
    opened = rows[0]["body"]
    state, number, revision = _boundary(rows, opened, timeline.entries, review, active)
    active = active and state != "closed" and writer.claimed()
    if state == "running" and not active:
        state = "idle"
    activity = _participant_activity(timeline.entries, providers, history.times, number, revision, active)
    if review and review.workflow_owned and state in {"running", "idle"}:
        for waiting in review.waiting_for_budget(review.unconfirmed()):
            entry = activity.get((waiting["role"], timeline.roster.get(waiting["seat"])))
            if entry is not None and entry.get("start_sequence") == waiting["started_seq"]:
                entry.update(state="waiting_for_budget", budget_denial=waiting["denial"])
    for (role, ordinal), participant in activity.items():
        member = len(timeline.roster) + 1 if role == "facilitator" else ordinal
        if participant["state"] == "in_progress" and (slot := slots.get(member)):
            participant["route_slot"] = slot
    ordinals = active_seats(opened.get("decision_method"), number, list(timeline.roster.values()))
    pending = {"state": "not_started" if state in {"closed", "sealed", "awaiting_owner"} else "pending"}
    seats = [{"ordinal": ordinal, **activity.get(("seat", ordinal), pending)} for ordinal in ordinals]
    snapshot = {"council_id": stream, "state": state, "coordinator_active": active, "round": number,
                "brief_revision": revision, "through_seq": rows[-1]["seq"], "seats": seats}
    if state in {"sealed", "closed"}:
        tail = rows[-1]["body"]
        decision = tail.get("decision") or tail
        if decision.get("stop_reason") in COUNCIL_STOP_TEXT:
            snapshot["stop_reason"] = decision["stop_reason"]
        if proof := decision.get("round_stability"):
            snapshot["round_stability"] = proof
    if quorum := _watch_quorum(opened, rows, timeline, review, state, number, revision):
        snapshot["quorum_reached"] = quorum
    if state == "paused":
        snapshot["pause_sequence"] = review.pause["seq"]
    elif state in {"sealed", "awaiting_owner"}:
        snapshot["seal_sequence"] = snapshot["through_seq"]
    if facilitator := activity.get(("facilitator", None)):
        snapshot["facilitator"] = facilitator
    elif opened.get("facilitator") and number > 1:
        snapshot["facilitator"] = pending
    return snapshot, timeline.entries


def watch_council(journal, workspace, council_id, emit, *, once=False, recorded_captures=False, until_quorum=False):
    stream = uuid.UUID(council_id).hex
    traces = CouncilTraceWatch(journal, workspace, stream) if recorded_captures else None
    history = _CouncilWatchHistory()
    previous = None
    while True:
        if traces:
            traces.read(fixed=once)
        # Producer records the dispatch receipt before its trace frame. Read
        # the journal after the files so even a new live frame can be linked.
        snapshot, entries = read_council_watch(journal, workspace, stream, history=history)
        if snapshot != previous and (previous is None or not once):
            emit(snapshot)
        if traces:
            traces.publish(entries, emit)
        if until_quorum:
            boundary_changed = previous is not None and any(
                previous[key] != snapshot[key] for key in ("round", "brief_revision")
            )
            if ("quorum_reached" in snapshot or boundary_changed
                    or snapshot["state"] in {"idle", "paused", "sealed", "awaiting_owner", "closed"}):
                return
        if traces:
            newly_closed = not once and snapshot["state"] == "closed" and (
                previous is None or previous["state"] != "closed"
            )
            if traces.backlog or newly_closed:
                previous = snapshot
                continue
        if once or (snapshot["state"] == "closed" and not (traces and traces.active)):
            return
        previous = snapshot
        sleep(1)


def format_council_watch(snapshot):
    coordinator = "coordinator active" if snapshot["coordinator_active"] else "coordinator idle"
    lines = [f"Council {snapshot['council_id']} · round {snapshot['round']} · brief {snapshot['brief_revision']}"
             f" · {snapshot['state'].replace('_', ' ')} · {coordinator} · through #{snapshot['through_seq']}"]
    if stop := COUNCIL_STOP_TEXT.get(snapshot.get("stop_reason")):
        lines.append(stop)
    if quorum := snapshot.get("quorum_reached"):
        phase = "round open" if snapshot["state"] in {"running", "idle"} else "round sealed"
        lines.append(f"Option {quorum['option']} reached quorum at #{quorum['at_sequence']}"
                     f" · {quorum['supporting_votes']} supporting votes · {phase}")
    participants = [(f"Seat {row['ordinal']}", row) for row in snapshot["seats"]]
    if "facilitator" in snapshot:
        participants.insert(0, ("Facilitator", snapshot["facilitator"]))
    for label, row in participants:
        details = [label, row["state"].replace("_", " ")]
        if outcome := row.get("outcome"):
            details.append(outcome.replace("_", " "))
        if row.get("reused_after_pause"):
            details.append(f"reused after pause #{row['pause_sequence']}")
        if "attempt" in row:
            details.append(f"attempt {row['attempt']}")
        if phase := row.get("model_phase"):
            outcome = phase["outcome"].replace("_", " ")
            phase_attempt = f" · phase attempt {phase['attempt']}" if "attempt" in phase else ""
            details.append(f"model call {phase['model_call']} · {phase['phase']}{phase_attempt} · {outcome}")
        if "sequence" in row:
            details.append(f"journal #{row['sequence']}")
        if recovery := row.get("queue_recovery_sequence"):
            details.append(f"queue recovery #{recovery}")
        if "prior_findings" in row:
            findings = row["prior_findings"]
            rounds = ", ".join(f"round {number}" for number in sorted({item["round"] for item in findings}))
            details.append(f"{len(findings)} prior findings" + (f" from {rounds}" if rounds else ""))
        if slot := row.get("route_slot"):
            state = "Queued for" if slot["state"] == "queued" else "Route slot granted for"
            details.append(f"{state} {slot['instance']}:{slot['model']} (capacity {slot['route_capacity']})")
        if "model" in row:
            details.append(f"{row['instance']}:{row['model']}")
        if "provider_phase" in row:
            details.append(format_provider_phase(row["provider_phase"]))
        details.extend(format_dispatch_timing(row.get("dispatch_timing")))
        details.extend(format_client_timing(row))
        details.extend(format_stream_activity(row.get("stream_activity")))
        if "exchange" in row:
            details.append(f"exchange {row['exchange']}")
        if "status_code" in row:
            details.append(f"HTTP {row['status_code']}")
        if code := row.get("stream_error_code"):
            details.append(f"stream error {code}")
        details.extend(format_wire_transfer(row.get("http_transfer"), outcome=row.get("http_outcome")))
        if "provider_outcome" in row:
            details.append(row["provider_outcome"].replace("_", " "))
        failure = row.get("provider_failure")
        if (route_failure := row.get("route_failure")) and route_failure != failure:
            details.append(f"Route diagnosis · {format_provider_failure(route_failure)}")
        if failure:
            details.append(format_provider_failure(failure))
        if message := COMPLETION_ISSUES.get(row.get("completion_issue")):
            details.append(message)
        if corrections := row.get("citation_offsets_corrected"):
            details.append(f"Citation offsets corrected · {corrections}")
        lines.append(" · ".join(details))
        if denial := row.get("budget_denial"):
            lines.append("  " + format_budget_denial(denial))
        lines.extend(f"  {line}" for line in context_rejection_lines(row.get("context_rejection")))
        if refit := row.get("context_refit"):
            lines.append(f"  {context_refit_line(refit)}")
        if tokenizer := TOKENIZER_PREFLIGHT_ISSUES.get(row.get("tokenizer_preflight")):
            lines.append(f"  {tokenizer}")
    return plain_output("\n".join(lines))
