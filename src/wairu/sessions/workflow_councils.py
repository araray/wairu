"""Admit and recover a native guarded council inside a typed workflow."""

from __future__ import annotations

import asyncio
import inspect
import json
from contextlib import nullcontext
from functools import partial

from wairu.config import load_default_config
from wairu.credentials import ProviderStartupError
from wairu.sessions.council import (
    LEGACY_COUNCIL_PARALLEL,
    CouncilRosterChanged,
    Seat,
    council_generation_policy,
    council_parallelism,
    council_roster,
    deliberate,
)
from wairu.sessions.council_decision import completed_recommendation, terminal_seal
from wairu.sessions.council_engine import DARWIN_COUNCIL_PHASES
from wairu.sessions.council_presets import CouncilPreset, restore_preset
from wairu.sessions.council_review import QUEUE_RECOVERY, CouncilReview
from wairu.sessions.council_roles import facilitator_system, voter_roles, voter_system
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.council_text_recovery import recover_council_replies, workflow_retry_requests
from wairu.sessions.journal import JournalWriter
from wairu.sessions.participant_engine import AdviceReplayConflict
from wairu.sessions.recorded_provider import batch_provider_checkpoints
from wairu.sessions.spending import (
    BUDGET_ADMISSION_BUSY, BudgetLedger, council_budget_output_limit, require_guarded_chat, valid_budget_denial,
    workspace_funds_changed,
)
from wairu.sessions.trace_capture import CouncilCapture
from wairu.sessions.trace_catalog import index_workflow_council_capture
from wairu.sessions.workflow_council_binding import (
    WORKFLOW_EVIDENCE_GUIDANCE, require_council_open, require_parent, unreserved_council_request_in,
)
from wairu.sessions.workflow_parent import workflow_effect
from wairu.sessions.worktree_advice import reviewer_prompts_digest

COUNCIL_BUDGET_WAIT = "council_budget_wait"
COUNCIL_CLIENT_UNAVAILABLE = "council_client_unavailable"
COUNCIL_UNCONFIRMED = "council_request_unconfirmed"


def council_preset_providers(config_path, preset: CouncilPreset) -> tuple[str, ...]:
    """What the preview must load to resolve a preset and its configured pools."""
    seats = (*preset.seats, preset.facilitator) if preset.facilitator else preset.seats
    providers = [seat.provider for seat in seats if seat.provider]
    if pools := {seat.pool_name for seat in seats if seat.pool_name}:
        from types import SimpleNamespace

        from llmcore.routing.pools import Pool

        from wairu.credentials import _load_provider_config

        config = _load_provider_config(SimpleNamespace(config_path=config_path))
        configured = {
            str(name).strip().lower(): section for name, section in dict(config.get("routing.pools", {}) or {}).items()
        }
        for name in sorted(pools):
            if name not in configured:
                raise ValueError(f"Unknown Council provider pool {name!r}")
            pool = Pool.from_config(name, configured[name])
            providers.extend(target.instance or target.provider for target in pool.targets)
    return tuple(dict.fromkeys(providers))


def _roster_startup_providers(roster):
    """Use the admitted instances, including every fallback and the facilitator."""
    return tuple(dict.fromkeys(
        name for row in roster["seats"]
        for name in (
            [candidate["instance"] for candidate in row["candidates"]] if row.get("candidates")
            else [row.get("instance") or row.get("provider")]
        )
        if name
    ))


def waiting_council_budget(record):
    if (not record.get("recovery_pending") or "council" not in record["request"]
            or record.get("reason") not in {COUNCIL_BUDGET_WAIT, COUNCIL_UNCONFIRMED}):
        return None
    service = record["service"]
    waiting = service.get("budget_waiting", ())
    if selection := service.get("authorized_retry"):
        # A selected resend can drive only its own replacement. Others still appear in watch.
        waiting = [row for row in waiting if row["started_seq"] == selection["replacement_seq"]]
    if not waiting:
        return None
    return (record["request"]["council"]["roster"]["budget_id"],
            min(row["denial"]["limit_nusd"] for row in waiting), min(row["denial"]["required_nusd"] for row in waiting))


def validate_council_recovery(service, reason):
    if service["through_seq"] == 0 and (
        reason != COUNCIL_CLIENT_UNAVAILABLE or service.keys() != {"council", "through_seq", "unconfirmed"}
        or service["unconfirmed"] != []
    ):
        raise ValueError("Unopened Workflow Council cannot have child receipts")
    unconfirmed = service.get("unconfirmed", [])
    if not isinstance(unconfirmed, list):
        raise ValueError("Invalid pending Workflow Council requests")
    for row in unconfirmed:
        if not isinstance(row, dict):
            raise ValueError("Invalid pending Workflow Council request")
        if "phase" not in row:
            continue
        phase = row["phase"]
        if (row.get("role") != "seat" or type(row.get("seat_started_seq")) is not int
                or type(row.get("started_seq")) is not int
                or not 1 < row["seat_started_seq"] < row["started_seq"] <= service["through_seq"]
                or not isinstance(phase, dict) or phase.keys() != {"name", "model_call", "phase_attempt"}
                or not isinstance(phase["name"], str) or phase["name"] not in DARWIN_COUNCIL_PHASES
                or type(phase["model_call"]) is not int or phase["model_call"] < 1
                or type(phase["phase_attempt"]) is not int or phase["phase_attempt"] < 1):
            raise ValueError("Invalid unconfirmed Workflow Council phase")
    if "authorized_retry" in service:
        selected = service["authorized_retry"]
        original = service.get("unconfirmed", [])
        if (not isinstance(selected, dict) or selected.keys() != {"selected_seq", "replacement_seq"}
                or type(selected["selected_seq"]) is not int or not 1 < selected["selected_seq"] < service["through_seq"]
                or not isinstance(original, list) or len(original) != 1 or not isinstance(original[0], dict)
                or original[0].get("started_seq") != selected["selected_seq"]
                or (selected["replacement_seq"] is not None and (
                    type(selected["replacement_seq"]) is not int
                    or not selected["selected_seq"] < selected["replacement_seq"] <= service["through_seq"]
                ))):
            raise ValueError("Workflow Council resend differs from the selected request")
    if "budget_waiting" not in service and reason != COUNCIL_BUDGET_WAIT:
        return
    waiting = service.get("budget_waiting", [])
    if (not isinstance(waiting, list) or any(
        not isinstance(row, dict) or row.keys() != {"started_seq", "role", "seat", "attempt", "denial"}
        or type(row["started_seq"]) is not int or not 1 < row["started_seq"] < service["through_seq"]
        or type(row["attempt"]) is not int or row["attempt"] < 1
        or not ((row["role"] == "seat" and isinstance(row["seat"], str) and row["seat"])
                or (row["role"] == "facilitator" and row["seat"] is None))
        or not valid_budget_denial(row["denial"]) or row["denial"]["scope"] != "workspace"
        for row in waiting
    )):
        raise ValueError("Invalid workflow Council budget wait")
    starts = [row["started_seq"] for row in waiting]
    if (len(set(starts)) != len(starts) or set(starts).intersection(
            row["started_seq"] for row in service.get("unconfirmed", ())
        ) or (reason == COUNCIL_BUDGET_WAIT and (not starts or service.get("unconfirmed")))):
        raise ValueError("Workflow Council budget waiting requests cannot be selected for resend")


def enroll_council(client, ledger, preset, runtime, budget: str, *, live_efforts=None, settings=None,
                   max_output_tokens=None) -> dict:
    settings = settings or {}
    defaults = load_default_config()["wairu"]["council"]
    max_seats = settings.get("workflow_max_seats", defaults["workflow_max_seats"])
    seat_seconds = settings.get("workflow_seat_seconds", defaults["workflow_seat_seconds"])
    batch_size = settings.get("provider_checkpoint_batch_size", defaults["provider_checkpoint_batch_size"])
    wait_setting = "workflow_wait_for_peer_reservations"
    wait_for_peers = settings.get(wait_setting, defaults[wait_setting])
    if type(wait_for_peers) is not bool:
        raise ValueError(f"[wairu.council] {wait_setting} must be a boolean")
    for name, value in (
        ("workflow_max_seats", max_seats),
        ("workflow_seat_seconds", seat_seconds),
        ("provider_checkpoint_batch_size", batch_size),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"[wairu.council] {name} must be a positive integer")
    if len(preset.seats) > max_seats:
        raise ValueError(f"This profile allows up to {max_seats} workflow voting seats")
    max_parallel = council_parallelism(settings=settings)
    require_guarded_chat(client, stream=True, scheduled=True)
    if "expected_destinations" not in inspect.signature(client.chat_with_usage).parameters:
        raise ValueError("Workflow councils need destination-bound llmcore requests")
    generation = council_generation_policy(
        max_output_tokens=max_output_tokens if max_output_tokens is not None else settings.get("max_output_tokens"),
        count_reasoning_tokens=settings.get("count_reasoning_tokens"),
        reasoning_tokens=settings.get("reasoning_tokens"),
        context_preflight=settings.get("context_preflight"),
        fit_darwin_advice=settings.get("fit_darwin_advice", defaults["fit_darwin_advice"]),
        output_budget_fit=settings.get("output_budget_fit"),
        enforce_output_budget=settings.get("enforce_output_budget", True),
        verified_reply_max_bytes=settings.get("verified_reply_max_bytes", defaults["verified_reply_max_bytes"]),
        fit_model_output=True,
    )
    workspace_limit = council_budget_output_limit(ledger.status(budget))
    limit = min(generation["max_output_tokens"], workspace_limit)
    system = voter_system(runtime, preset.knowledge) + WORKFLOW_EVIDENCE_GUIDANCE
    facilitator_prompt = (
        facilitator_system(runtime, preset.order) + WORKFLOW_EVIDENCE_GUIDANCE
        if preset.facilitator
        else None
    )
    roles = voter_roles(runtime, preset.roles, system)
    _, _, roster = council_roster(
        client,
        preset.seats,
        preset.facilitator,
        preset.rounds,
        budget,
        limit,
        roles=roles,
        order=preset.order,
        knowledge=preset.knowledge,
        quorum=preset.quorum,
        guarded_stream=True,
        bind_destinations=True,
        live_efforts=live_efforts,
        generation_policy=generation,
        workspace_output_limit=workspace_limit,
        max_parallel=max_parallel,
    )
    if roster["one_attempt_total_nusd"] is None:
        raise ValueError("Workflow councils require metered routes for all participants")
    if roles:
        roster["ballot_instructions"] = system
    return {
        "preset": preset.snapshot(),
        "roster": roster,
        "prompts_sha256": reviewer_prompts_digest(system, facilitator_prompt),
        "seat_seconds": seat_seconds,
        "wait_for_peer_reservations": wait_for_peers,
        "provider_checkpoint_batch_size": batch_size,
    }


def prepare_council(arguments: dict, authority: dict) -> dict:
    question = arguments["question"].strip()
    options = [option.strip() for option in arguments["options"]]
    if not question or len(question.encode()) > 8192:
        raise ValueError("A workflow council needs a question up to 8 KiB")
    if len(set(options)) != len(options) or any(
        not option or len(option.encode()) > 128 for option in options
    ):
        raise ValueError("Choose distinct, nonempty council options up to 128 UTF-8 bytes each")
    evidence = {"schema": "wairu.workflow.evidence.v1", "text": arguments.get("evidence", "")}
    brief = {"question": question, "options": options, "evidence": evidence}
    if len(json.dumps(brief, ensure_ascii=False).encode()) > 48 * 1024:
        raise ValueError("The workflow council brief exceeds 48 KiB")
    required = arguments.get("require_recommendation", False)
    if type(required) is not bool:
        raise ValueError("A workflow council recommendation requirement must be a boolean")
    return {"arguments": brief, "council": authority, **({"require_recommendation": True} if required else {})}


def _load(writer, effect):
    with writer.journal.transaction() as db:
        admission = db.execute(
            "SELECT workspace, parent, category FROM streams WHERE id=?", (writer.id,)
        ).fetchone()
    if admission is None:
        return None
    if tuple(admission) != (writer.workspace, writer.parent, writer.category):
        raise ValueError("The native council belongs to a different workflow invocation")
    events = list(writer.journal.replay(writer.workspace, "council", writer.id))
    previous = CouncilReview(writer.id, events, writer)
    previous.require_owner(writer.parent)
    if previous.opened.get("workflow") != effect:
        raise ValueError("The native council belongs to a different workflow invocation")
    writer.tail = events[-1]["seq"]
    return previous


def _unreserved_starts(db, requests, *, review, writer):
    opened = review.opened
    if not review.workflow_owned or opened.get("transport") != review.stream_transport:
        return set()
    require_council_open(db, writer, opened["workflow"], opened)
    ledger = BudgetLedger(writer.journal, writer.workspace)
    budget = opened["budget_id"]
    waiting = {row["started_seq"]: row["denial"] for row in review.waiting_for_budget(requests)}
    balance = ledger.status_in(db, budget) if waiting else {}
    starts = {event["seq"]: event for event in review.eligible_events()}
    proved = set()
    for request in requests:
        sequence = request["started_seq"]
        if (denial := waiting.get(sequence)) and not workspace_funds_changed(balance, denial):
            continue
        if unreserved_council_request_in(db, writer, budget, starts.get(sequence), request):
            proved.add(sequence)
    return proved


def _workflow_council_phase(previous, seats, facilitator, retry_request):
    """Choose a startup route from the work that still needs a provider."""
    if previous is None:
        return seats[0], False
    if previous.needs_no_provider():
        return None, False
    if retry_request is not None:
        role, name = previous.retry_participant(retry_request)
        return (facilitator if role == "facilitator" else next(seat for seat in seats if seat.name == name)), False

    parked = previous.parallel_budget_waiters()

    def participants(*, current_round_only=False):
        settled, agenda = previous.settled_routes(current_round_only=current_round_only)
        needed = [seat for seat in seats if seat.name not in settled and seat.name not in parked]
        if facilitator is not None and not agenda:
            needed.append(facilitator)
        return needed

    needed = participants()
    pending = participants(current_round_only=True) if previous.automatic else needed
    finish_round = pending != needed
    if finish_round and previous.ready_to_seal():
        return None, True
    return next((seat for seat in pending if seat.provider), (pending or needed or seats)[0]), finish_round


async def run_council(
    client_factory, runtime_factory, workflow_writer, step, call_id, request, *, capture=None, retry_request=None,
    scoped_client=None,
):
    from llmcore.exceptions import LLMCoreError

    run_id = workflow_writer.id
    effect = workflow_effect(run_id, step, call_id, request)
    writer = JournalWriter(
        workflow_writer.journal, workflow_writer.workspace, f"workflow-{run_id}", "council", call_id
    )
    authority = request["council"]
    roster = authority["roster"]
    if scoped_client is not None:
        client_factory = partial(scoped_client, startup_providers=_roster_startup_providers(roster))
    batch_size = authority.get("provider_checkpoint_batch_size")
    required = request.get("require_recommendation") is True
    with writer.claim():
        previous = await asyncio.to_thread(_load, writer, effect)
        sealed = previous and previous.seals and terminal_seal(previous.seals[-1]["body"], roster["rounds"])
        if previous and previous.events[-1]["kind"] == "council.closed":
            return _result(previous, recovered=True, require_recommendation=required)
        retry_cursor = None
        authorized = None
        if previous and not sealed:
            if previous.unconfirmed() and (previous.opened.get("generation_policy") or {}).get("verified_reply_max_bytes"):
                check = partial(require_council_open, writer=writer, effect=effect, opened=previous.opened)
                await asyncio.to_thread(recover_council_replies, previous, check=check)
            authorized = await asyncio.to_thread(previous.unadmitted_workflow_retry)
            if authorized:
                original = authorized["request"]["started_seq"]
                replacement = authorized.get("replacement")
                if replacement and (waiting := previous.waiting_for_budget([replacement])):
                    ledger = BudgetLedger(writer.journal, writer.workspace)
                    balance = await asyncio.to_thread(ledger.status, roster["budget_id"])
                    if not workspace_funds_changed(balance, waiting[0]["denial"]):
                        return await asyncio.to_thread(_pending, previous, previous.unconfirmed(), authorized=authorized)
                    if retry_request is None:
                        retry_request = original
                if retry_request != original:
                    return await asyncio.to_thread(_pending, previous, previous.unconfirmed(), authorized=authorized)
                retry_cursor = authorized["through_seq"]
            elif previous.unconfirmed():
                unresolved = previous.unconfirmed()
                targets = await asyncio.to_thread(workflow_retry_requests, previous, unresolved) if retry_request else ()
                if any(row["started_seq"] == retry_request for row in targets):
                    retry_cursor = writer.tail
                else:
                    proof = partial(_unreserved_starts, review=previous, writer=writer)
                    await previous.recover_queued(writer, before_dispatch=proof)
                    unresolved = previous.unconfirmed()
                    if unresolved:
                        parked = previous.parallel_budget_waiters(unresolved)
                        settled, _ = previous.settled_routes(current_round_only=True)
                        roster_names = {seat["name"] for seat in previous.opened["pinned_seats"]}
                        if not parked or roster_names <= parked | settled:
                            return await asyncio.to_thread(_pending, previous, unresolved)
                    retry_request = None
        try:
            capture_options = {"workspace": writer.workspace} if isinstance(capture, CouncilCapture) else {}
            capture_scope = capture(call_id, **capture_options) if capture else nullcontext()
            checkpoints = batch_provider_checkpoints(writer.journal, batch_size) if batch_size is not None else nullcontext()
            async with capture_scope as trace, checkpoints:
                if trace is not None:
                    await asyncio.to_thread(index_workflow_council_capture, writer, effect, trace)
                if sealed:
                    memo = previous.report(previous.seals, awaiting=False)
                    sequence = await writer.record(
                        "memo", "council.closed", memo,
                        before_insert=partial(require_parent, child=writer, effect=effect),
                    )
                    if trace:
                        trace.council_event(
                            "council.closed", revision=memo["brief_revision"],
                            status=memo["status"], journal_seq=sequence,
                        )
                else:
                    preset = restore_preset(authority["preset"])
                    seats, facilitator = list(preset.seats), preset.facilitator
                    if previous:
                        seats = [Seat.from_record(pin) for pin in previous.opened["pinned_seats"]]
                        pin = previous.opened["pinned_facilitator"]
                        facilitator = Seat.from_record(pin) if pin else None
                    drive = partial(
                        deliberate,
                        seats=seats,
                        facilitator=facilitator,
                        writer=writer,
                        budget_id=roster["budget_id"],
                        rounds=roster["rounds"],
                        seat_seconds=authority["seat_seconds"],
                        preset=authority["preset"],
                        order=preset.order,
                        knowledge=preset.knowledge,
                        expected_roster=roster["sha256"],
                        reviewer_prompts_sha256=authority["prompts_sha256"],
                        role_selectors=preset.roles,
                        guarded_stream=True,
                        max_parallel=roster.get("max_parallel", LEGACY_COUNCIL_PARALLEL),
                        workflow_effect=effect,
                        item_budget_nusd=request.get("item", {}).get("max_spend_nusd"),
                        wait_for_peer_reservations=authority.get("wait_for_peer_reservations", False),
                        provider_checkpoint_batch_size=batch_size,
                        trace=trace,
                        **({} if previous else roster.get("generation_policy", {})),
                        **request["arguments"],
                    )
                    current = previous
                    while True:
                        selected = retry_request if retry_cursor is not None else None
                        first, finish_round = _workflow_council_phase(current, seats, facilitator, selected)
                        phase = partial(
                            drive, previous=current, retry_unknown_at=retry_cursor, retry_request=selected,
                            stop_after_current_round=finish_round,
                        )
                        if first is None:
                            await phase(None, None)
                        else:
                            async with client_factory(first.provider, first.model) as client:
                                await phase(client, None if current else runtime_factory())
                        if retry_cursor is None and not finish_round:
                            break
                        resumed = await asyncio.to_thread(_load, writer, effect)
                        last = resumed.events[-1]
                        if (last["kind"] == "council.closed" or resumed.unconfirmed() or resumed.undispatched_retry
                                or (finish_round and (
                                    last["kind"] != "round.sealed" or last["seq"] <= current.events[-1]["seq"]
                                ))):
                            break
                        current, retry_cursor = resumed, None
        except (CouncilRosterChanged, AdviceReplayConflict, LLMCoreError, ProviderStartupError) as exc:
            if isinstance(exc, AdviceReplayConflict):
                reason = "council_phase_changed"
            elif isinstance(exc, CouncilRosterChanged):
                reason = "council_roster_changed"
            else:
                reason = COUNCIL_CLIENT_UNAVAILABLE
            saved = await asyncio.to_thread(_load, writer, effect)
            if saved is not None:
                if saved.events[-1]["kind"] == "council.closed":
                    return _result(saved, recovered=True, require_recommendation=required)
                authorized = await asyncio.to_thread(saved.unadmitted_workflow_retry)
                return await asyncio.to_thread(_pending, saved, saved.unconfirmed(), authorized=authorized, reason=reason)
            if isinstance(exc, ProviderStartupError):
                return {
                    "state": "running",
                    "recovery_pending": True,
                    "reason": reason,
                    "service": {"council": call_id, "through_seq": 0, "unconfirmed": []},
                }
            return {
                "state": "failed",
                "reason": reason,
                "service": {"council": call_id,
                            "error": type(exc).__name__ if isinstance(exc, LLMCoreError) else str(exc)[:1024]},
            }
        return await asyncio.to_thread(
            _result, await asyncio.to_thread(_load, writer, effect), recovered=previous is not None,
            require_recommendation=required,
        )


def _pending(saved: CouncilReview, unresolved: list[dict], *, reason=COUNCIL_UNCONFIRMED, authorized=None) -> dict:
    waiting = saved.waiting_for_budget(unresolved)
    if reason != COUNCIL_UNCONFIRMED:
        last = saved.events[-1]
        if last["kind"] == QUEUE_RECOVERY and last["body"].get("proof") == "no_reservation":
            waiting.extend(saved.waiting_for_budget(last["body"]["requests"]))
    if authorized:
        unresolved = [authorized["request"]]
        if phase_seq := authorized.get("replacement_phase_seq"):
            root = authorized["replacement"]["started_seq"]
            waiting = [
                {**row, "started_seq": phase_seq, "attempt": authorized["request"]["phase"]["phase_attempt"] + 1}
                if row["started_seq"] == root else row for row in waiting
            ]
    if waiting:
        starts = {row["started_seq"] for row in waiting}
        unresolved = [row for row in unresolved if row["started_seq"] not in starts]
        if not unresolved and reason == COUNCIL_UNCONFIRMED:
            reason = COUNCIL_BUDGET_WAIT
    if not authorized:
        unresolved = workflow_retry_requests(saved, unresolved)
    return {
        "state": "running",
        "recovery_pending": True,
        "reason": reason,
        "service": {
            "council": saved.council_id,
            "through_seq": saved.events[-1]["seq"],
            "unconfirmed": unresolved,
            **({"authorized_retry": {"selected_seq": authorized["request"]["started_seq"],
                                    "replacement_seq": authorized.get("replacement_phase_seq") or
                                    (authorized.get("replacement") or {}).get("started_seq")}}
               if authorized else {}),
            **({"budget_waiting": waiting} if waiting else {}),
        },
    }


def _result(saved: CouncilReview, *, recovered: bool, require_recommendation: bool) -> dict:
    event = saved.events[-1]
    service = {"council": saved.council_id, "through_seq": event["seq"]}
    if event["kind"] != "council.closed":
        unresolved, authorized = saved.unconfirmed(), saved.unadmitted_workflow_retry()
        if unresolved or authorized:
            return _pending(saved, unresolved, authorized=authorized)
        return {"state": "unconfirmed", "reason": "council_memo_unconfirmed", "service": service}
    report = event["body"]
    service.update(
        seal_seq=saved.seals[-1]["seq"],
        status=report["status"],
        votes=report["votes"],
        rounds=len(saved.seals),
        recommendation=report["recommendation"],
    )
    seats = [seat for seal in saved.seals for seat in seal["body"]["decision"]["seats"]]
    facilitations = [round_.get("facilitation") for round_ in report["rounds"]]
    if waits := sum(seat.get("budget_waits", 0) for seat in seats):
        service.update(budget_waits=waits, budget_wait_ms=sum(seat.get("budget_wait_ms", 0) for seat in seats))
    unknown = any(
        row and row["status"] in {"budget_unconfirmed", BUDGET_ADMISSION_BUSY, "schedule_release_failed"}
        for row in [*seats, *facilitations]
    )
    if saved.seals[-1]["body"]["decision"].get("stop_reason") == RANKED_SEARCH_REVOKED:
        return {"state": "unconfirmed" if unknown else "failed", "reason": RANKED_SEARCH_REVOKED, "service": service}
    if unknown or any(seat["status"] not in {"voted", "abstained"} for seat in seats):
        reason = "council_ballots_incomplete"
        if not unknown and any(seat["status"] == "budget_denied" for seat in seats):
            reason = "council_budget_denied"
        return {
            "state": "unconfirmed" if unknown else "failed",
            "reason": reason,
            "service": service,
        }
    if require_recommendation and not completed_recommendation(report):
        return {"state": "failed", "reason": "council_recommendation_required", "service": service}
    rows = []
    for seat in report["seats"]:
        ballot = {
            key: value.encode()[:512].decode(errors="ignore") if isinstance(value, str) else value
            for key, value in seat["ballot"].items()
        }
        rows.append(
            {
                "seat": seat["seat"],
                "status": seat["status"],
                "resolved": seat["resolved"],
                "ballot": ballot,
            }
        )
    return {
        "state": "succeeded",
        "service": service,
        "value": {
            "council": saved.council_id,
            "rounds": len(saved.seals),
            "status": report["status"],
            "recommendation": report["recommendation"] or "",
            "text": json.dumps(rows, ensure_ascii=False, separators=(",", ":")),
        },
        **({"recovery": "sealed_council"} if recovered else {}),
    }
