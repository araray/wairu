"""Recover a bound OpenRouter charge and reuse its verified text completion."""

import asyncio
from dataclasses import dataclass

from wairu.credentials import CredentialError, open_provider_instance, openrouter_account_settings
from wairu.sessions.managed_accounting import recover_with_accounting_wait
from wairu.sessions.spending import BudgetLedger


class OpenRouterReconciliationError(ValueError):
    def __init__(self, outcome: str, message: str):
        super().__init__(message)
        self.outcome = outcome


async def reconcile_openrouter_charge(ledger, budget, attempt, *, config_path=None, capture=None, exchange=None,
                                      session_keys=None, provider=None, wait_seconds=None, initial_pending=None,
                                      lookup_observer=None, allow_cancelled=False):
    from llmcore.exceptions import LLMCoreError, ProviderError
    from llmcore.providers.openrouter_provider import OPENROUTER_BASE_URL, OpenRouterProvider
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending, generation_fingerprint

    report, identifier = await asyncio.to_thread(ledger.openrouter_attempt, budget, attempt)
    if report["state"] in {"settled", "overrun"}:
        return report
    instance = report["quote"]["configured_instance"]
    if capture is not None:
        from wairu.sessions.trace_generation import read_trace_generation

        captured, identifier = await asyncio.to_thread(read_trace_generation, capture, exchange)
        if identifier is None or captured["instance"] != instance:
            raise ValueError("The trace exchange did not confirm a generation from the recorded provider instance.")
    if identifier is None:
        raise OpenRouterReconciliationError(
            "trace_required", "This hold has no saved lookup ID. Supply a matching retained trace exchange.",
        )
    if generation_fingerprint(identifier) != report["receipt"]["openrouter_generation_sha256"]:
        raise ValueError("The lookup ID differs from the generation bound to this attempt.")

    async def read_charge(active_provider):
        if not isinstance(active_provider, OpenRouterProvider) or active_provider._direct_base_url() != OPENROUTER_BASE_URL:
            raise ValueError("The resolved origin differs from OpenRouter.")
        options = {"lookup_observer": lookup_observer} if lookup_observer is not None else {}
        if wait_seconds is None:
            return await active_provider.get_generation_usage(identifier, wait_for_record=True, **options)

        async def lookup():
            try:
                return await active_provider.get_generation_usage(identifier, wait_for_record=False, **options)
            except TimeoutError:
                raise OpenRouterAccountingPending("OpenRouter accounting timed out") from None
            except ProviderError as exc:
                if exc.status_code not in {404, 429}:
                    raise
                raise OpenRouterAccountingPending("OpenRouter accounting is pending", provider_error=exc) from None

        return await recover_with_accounting_wait(
            lookup, after_dispatch=initial_pending is not None, initial_pending=initial_pending, wait_seconds=wait_seconds,
        )

    try:
        if provider is not None:
            evidence = await read_charge(provider)
        else:
            settings = await openrouter_account_settings(instance, config_path)
            async with open_provider_instance(instance, settings, session_keys=session_keys) as active_provider:
                evidence = await read_charge(active_provider)
    except OpenRouterAccountingPending as exc:
        if exc.provider_error is None or exc.provider_error.status_code != 429:
            raise OpenRouterReconciliationError(
                "pending", "OpenRouter accounting is still pending. The reservation remains held.",
            ) from None
        raise OpenRouterReconciliationError(
            "pending", "OpenRouter rate-limited accounting. The reservation remains held.",
        ) from None
    except TimeoutError:
        raise OpenRouterReconciliationError(
            "pending", "OpenRouter accounting timed out. The reservation remains held.",
        ) from None
    except (CredentialError, LLMCoreError) as exc:
        status = getattr(exc, "status_code", None)
        if status == 404:
            raise OpenRouterReconciliationError(
                "pending", "OpenRouter has no accounting record yet. The reservation remains held.",
            ) from None
        if status == 429:
            raise OpenRouterReconciliationError(
                "pending", "OpenRouter rate-limited accounting. The reservation remains held.",
            ) from None
        if status in {401, 403} or isinstance(exc, CredentialError):
            raise OpenRouterReconciliationError(
                "credential_error", "OpenRouter rejected the lookup. Check the recorded instance's credential.",
            ) from None
        raise OpenRouterReconciliationError(
            "lookup_failed", "Could not read the verified charge from the recorded OpenRouter instance.",
        ) from None
    flags = {"allow_cancelled": True} if allow_cancelled and evidence.cancelled else {}
    await asyncio.to_thread(ledger.finish, budget, report["owner"], attempt, None, None, charge=evidence, **flags)
    settled, _ = await asyncio.to_thread(ledger.openrouter_attempt, budget, attempt)
    return settled


async def reconcile_openrouter_budget(ledger, budget, *, config_path=None):
    """Check each outstanding managed hold once using its recorded instance."""
    from llmcore.providers.openrouter_spending import OPENROUTER_MANAGED_BILLING

    snapshot = await asyncio.to_thread(ledger.status, budget, attempts=True)
    results = []
    for attempt in snapshot["attempts"]:
        quote = attempt["quote"]
        if attempt["state"] != "unknown" or quote.get("charge_basis") != OPENROUTER_MANAGED_BILLING:
            continue
        row = {"id": attempt["id"], "configured_instance": quote["configured_instance"]}
        if not (attempt["receipt"] or {}).get("openrouter_generation_sha256"):
            results.append({**row, "outcome": "unbound"})
            continue
        try:
            charge = await reconcile_openrouter_charge(ledger, budget, row["id"],
                                                       config_path=config_path, wait_seconds=0, allow_cancelled=True)
        except OpenRouterReconciliationError as exc:
            results.append({**row, "outcome": exc.outcome, "message": str(exc)})
        except ValueError:
            results.append({**row, "outcome": "rejected", "message": "The record did not match the saved charge."})
        else:
            results.append({**row, "outcome": charge["state"], "settled": charge["settled"],
                            **({"cancelled": True} if (charge["receipt"] or {}).get("openrouter_cancelled") else {})})
    balance = await asyncio.to_thread(ledger.status, budget)
    return {**balance, "attempts": results}


@dataclass(frozen=True)
class RecoveredCouncilReply:
    start: dict
    reply: dict

    def for_start(self, opening: dict, revision: int, attempt: int) -> dict:
        start = {key: value for key, value in self.start["body"].items()
                 if key not in {"private_resumed_from", "private_resumed_parent_at"}}
        if start != {**opening, "brief_revision": revision, "attempt": attempt}:
            raise ValueError("The saved completion belongs to a different council brief")
        return self.reply


def check_managed_text_charge(ledger, db, budget, owner, seat, record):
    quote, model = seat["openrouter_quote"], seat["model"]
    proof = record.get("openrouter_spend")
    billed = quote.get("canonical_model") or model
    if (not isinstance(proof, dict) or proof.get("charge_basis") != quote["charge_basis"]
            or proof.get("billed_model", model) != billed or record.get("reported_model") not in (model, billed)
            or record.get("configured_instance") != seat["instance"] or record.get("budget_owner") != owner
            or record.get("resolved") != f"{seat['adapter']}:{model}"
            or record.get("destination_revision") != seat["destination_revision"]):
        raise ValueError("The saved reply lacks its managed OpenRouter charge")
    fee = proof["reported_fee_usd"]
    if not isinstance(fee, str):
        raise ValueError("The saved reply lacks its exact OpenRouter fee")
    return ledger.check_settled(
        db, budget, owner, proof["attempt"], model,
        {key: record["usage"][key] for key in ("prompt_tokens", "completion_tokens")},
        quote=quote, generation_sha256=proof["openrouter_generation_sha256"], reported_fee_usd=fee,
    )


def managed_recovery_provider(client, instance):
    """Return the loaded provider for the recorded route, if it is available."""
    from llmcore.exceptions import ConfigError

    from wairu.credentials import released_provider_needs_key

    if client is None or not instance or released_provider_needs_key(client, instance):
        return None
    try:
        return client.get_provider(instance)
    except ConfigError:
        return None


async def read_managed_text_reply(ledger, budget, owner, started, requested, seat, *, read_accounting=True, **lookup):
    saved = await asyncio.to_thread(ledger.managed_text_completion, budget, owner, started)
    if saved is None:
        return None
    charge, completion = saved
    quote = seat["openrouter_quote"]
    if charge["quote"] != quote or completion["destination_revision"] != seat["destination_revision"]:
        raise ValueError("The saved OpenRouter completion differs from its admitted destination or quote")
    if charge["state"] == "unknown" and read_accounting:
        if (provider := lookup.get("provider")) is not None:
            if provider.chat_destination_revision() != seat["destination_revision"]:
                raise ValueError("The admitted OpenRouter destination changed during accounting")
        charge = await reconcile_openrouter_charge(ledger, budget, charge["id"], **lookup)
    if charge["state"] != "settled":
        return None
    receipt = charge["receipt"]
    if "openrouter_cancelled" in receipt:
        return None
    model = seat["model"]
    if (receipt.get("model") != model or receipt.get("billed_model") != quote.get("canonical_model")
            or completion["reported_model"] not in (model, quote.get("canonical_model") or model)):
        raise ValueError("The saved response and settled charge have different model identities")
    counts = receipt["usage"]
    proof = {key: receipt[key] for key in ("charge_basis", "openrouter_generation_sha256", "reported_fee_usd", "billed_model")
             if key in receipt}
    return {
        **completion, "requested": requested, "resolved": f"{seat['adapter']}:{model}",
        "configured_instance": seat["instance"], "budget_owner": owner,
        "usage": {**counts, "total_tokens": sum(counts.values()), "token_source": "provider"},
        "openrouter_spend": {**proof, "attempt": charge["id"]}, "status": "returned",
        "completion_recovered": True,
    }


COUNCIL_PHASE_RETRY = "owner.phase_retry_authorized"


def council_phase_owner(owner: str, number: int, attempt: int = 1) -> str:
    suffix = f"/retry/{attempt}" if attempt > 1 else ""
    return f"{owner}/phase/{number}{suffix}/"


def council_phase_history(events, root):
    """Project the active start for each phase and any authorized replacement."""
    phases = []
    retry = None
    for event in events:
        kind, body = event["kind"], event["body"]
        if kind not in {"seat.phase_started", COUNCIL_PHASE_RETRY} or body.get("started_seq") != root["seq"]:
            continue
        number = body.get("model_call")
        root_body = root["body"]
        if (type(number) is not int or number < 1 or event["seq"] <= root["seq"]
                or any(body.get(key) != root_body.get(key) for key in ("round", "brief_revision", "seat", "attempt"))):
            raise ValueError("The Darwin phase differs from its original Council seat")
        if kind == COUNCIL_PHASE_RETRY:
            previous = phases[-1] if phases else None
            if (retry or previous is None or number != len(phases) or body.get("retry_of") != previous["seq"]
                    or body.get("phase_attempt") != previous["body"].get("phase_attempt", 1) + 1):
                raise ValueError("The Darwin retry differs from its failed phase")
            retry = event
            continue
        attempt = body.get("phase_attempt", 1)
        if (type(attempt) is not int or attempt < 1
                or body.get("budget_owner") != council_phase_owner(root_body["budget_owner"], number, attempt)):
            raise ValueError("The Darwin phase has a different budget owner")
        if retry:
            authorization = retry["body"]
            prior = phases[-1]["body"]
            if (number != len(phases) or attempt != authorization["phase_attempt"]
                    or body.get("retry_of") != authorization["retry_of"]
                    or any(body.get(key) != prior.get(key) for key in ("phase", "input_sha256"))):
                raise ValueError("The Darwin replacement differs from its authorized input")
            phases[-1] = event
            retry = None
        else:
            if number != len(phases) + 1 or attempt != 1 or "retry_of" in body:
                raise ValueError("The Darwin phase has no matching retry authorization")
            phases.append(event)
    return phases, retry


def _phase_has_attempt(ledger, budget, owner):
    with ledger.journal.transaction() as db:
        return ledger.has_owner_attempts(db, budget, owner)


def _replayable_council_phases(ledger, budget, phases, seat, replacement=None):
    for event in phases:
        owner = event["body"]["budget_owner"]
        saved = ledger.managed_text_completion(budget, owner, event["seq"])
        if event["seq"] == replacement:
            return saved is None and _phase_has_attempt(ledger, budget, owner)
        if saved is None:
            if replacement is not None or _phase_has_attempt(ledger, budget, owner):
                return False
            continue
        charge, completion = saved
        if (charge["quote"] != seat["openrouter_quote"]
                or completion["destination_revision"] != seat["destination_revision"]):
            raise ValueError("The saved Darwin phase differs from its admitted destination or quote")
        if (charge["state"] not in {"unknown", "settled", "overrun"}
                or (charge.get("receipt") or {}).get("openrouter_cancelled")):
            return False
    return replacement is None


def council_phase_retry(review, pending, request, cursor, *, preview=False):
    """Build a replacement receipt only when the saved phase prefix can be replayed."""
    events = review.eligible_events()
    selected = next((row for row in events if row["seq"] == request and row["kind"] == "seat.phase_started"), None)
    if not selected or not selected["body"].get("budget_owner"):
        return None
    root_seq = selected["body"]["started_seq"]
    root = next((event for event in events if event["seq"] == root_seq and event["kind"] == "seat.started"), None)
    if not root or not any(item["started_seq"] == root_seq for item in pending):
        raise ValueError(f"Phase #{request} is not unconfirmed at this cursor")
    seat = next((row for row in review.opened["pinned_seats"] if row["name"] == root["body"]["seat"]), None)
    from wairu.sessions.council_text_recovery import direct_phases_replayable, uses_direct_phase_replay

    if not seat or seat.get("engine") != "darwin" or not (seat.get("openrouter_quote") or uses_direct_phase_replay(seat)):
        if preview:
            return None
        raise ValueError("Select a phase from a recorded replayable Darwin seat")
    phases, authorization = council_phase_history(events, root)
    if authorization or not phases or phases[-1]["seq"] != request:
        raise ValueError(f"Phase #{request} is not the current Darwin phase")
    writer = review.writer
    budget = review.opened["budget_id"]
    ledger = BudgetLedger(writer.journal, writer.workspace)
    replayable = _replayable_council_phases if seat.get("openrouter_quote") else direct_phases_replayable
    if not replayable(ledger, budget, phases, seat, request):
        if preview:
            return None
        raise ValueError("This phase cannot be retried. Its reply is saved or an earlier phase is unavailable.")
    body = selected["body"]
    return {
        **{key: body[key] for key in ("round", "brief_revision", "seat", "attempt", "model_call", "started_seq")},
        "through_seq": cursor, "retry_of": request, "phase_attempt": body.get("phase_attempt", 1) + 1,
    }


async def recover_managed_council_phase(client, ledger, budget, owner, source, seat, wait_seconds):
    saved = await asyncio.to_thread(ledger.managed_text_completion, budget, owner, source)
    if saved is None:
        if await asyncio.to_thread(_phase_has_attempt, ledger, budget, owner):
            return {"status": "reply_unconfirmed"}
        return None
    charge, _ = saved
    if charge["state"] == "overrun":
        return {"status": "budget_overrun"}
    provider = client.get_provider(seat.instance) if charge["state"] == "unknown" else None
    try:
        reply = await read_managed_text_reply(
            ledger, budget, owner, source, seat.target, seat.record(),
            provider=provider, wait_seconds=wait_seconds, read_accounting=provider is not None,
        )
    except OpenRouterReconciliationError:
        return {"status": "accounting_pending"}
    if reply is not None:
        return reply
    current, _ = await asyncio.to_thread(ledger.openrouter_attempt, budget, charge["id"])
    return {"status": "budget_overrun" if current["state"] == "overrun" else "reply_unconfirmed"}


async def recover_openrouter_council(review, *, config_path=None, session_keys=None, read_accounting=True):
    """Recover only the unfinished requests in the admitted revision and round."""
    writer = review.writer
    budget = review.opened["budget_id"]
    ledger = BudgetLedger(writer.journal, writer.workspace)
    starts = {event["seq"]: event for event in review.eligible_events()}
    seats = {row["name"]: row for row in review.opened["pinned_seats"]}
    boundary = review.active_boundary()
    if boundary is None:
        return

    async def recover(item):
        start = starts.get(item["started_seq"])
        if start is None:
            return
        role, name = item["role"], item["seat"]
        seat = seats[name] if role == "seat" else review.opened["pinned_facilitator"]
        body = start["body"]
        if (not seat or not seat.get("openrouter_quote") or not body.get("budget_owner")
                or body.get("round", body.get("for_round")) != boundary["round"]
                or body.get("brief_revision") != boundary["brief_revision"]):
            return
        if seat.get("engine") == "darwin":
            phases, retry = council_phase_history(starts.values(), start)
            replacement = retry["body"]["retry_of"] if retry else None
            if await asyncio.to_thread(_replayable_council_phases, ledger, budget, phases, seat, replacement):
                review.replayable_phase_roots.add(start["seq"])
            return
        owner = body["budget_owner"]
        guard = await asyncio.to_thread(ledger.bind, budget, owner)
        reply = await read_managed_text_reply(
            ledger, budget, owner, start["seq"], body["requested"], seat, read_accounting=read_accounting,
            config_path=config_path, session_keys=session_keys,
            wait_seconds=min(review.opened["seat_seconds"], guard.accounting_wait_seconds),
        )
        if reply is not None:
            review.recovered[(role, name)] = RecoveredCouncilReply(start, reply)

    results = await asyncio.gather(*(recover(item) for item in review.unconfirmed()), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
