"""Bind recorded Darwin model phases to the workspace spending ledger."""

import asyncio
import json
import re
from collections import deque
from dataclasses import asdict
from functools import partial
from importlib.util import find_spec
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.coding_pool import MAX_POOL_COOLDOWN_MS, CodingPool, cooldown_status
from wairu.sessions.darwin_attempts import native_context_receipts, phase_input_limit
from wairu.sessions.darwin_retry import provider_request_digest
from wairu.sessions.journal import contract_digest
from wairu.sessions.spending import BudgetLedger, _has_table
from wairu.sessions.trace_provider import valid_native_input

PARENT_SPEND = "darwin_parent_spend"
PARENT_ATTEMPT = "darwin_parent_attempt"
PARENT_REJECTION = "darwin_parent_rejection"
PARENT_POOL_RETRY = "darwin.pool_retry_authorized"
POOL_INPUT_EXHAUSTED = "darwin_pool_input_exhausted"
_PROOFS = "darwin_guarded_replies"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REPAIR_PHASE = "response_repair"


def guarded_reply_limit(config):
    limit = config.get("headless_guarded_reply_bytes", 2097152)
    if type(limit) is not int or not 0 < limit < 2**31:
        raise ValueError("[wairu.darwin].headless_guarded_reply_bytes must be a positive 32-bit integer.")
    return limit


def validate_parent_spend(scope, route, config):
    common = {"budget", "adapter", "destination", "quote", "max_bytes"}
    pooled = {"pool", "pool_output_limit", "pool_provider_scopes", "routing_settings"}
    if (not isinstance(scope, dict) or scope.keys() not in (common, common | pooled, common | pooled | {"input_limit_failover"})
            or not isinstance(scope["budget"], str) or not re.fullmatch(r"[0-9a-f]{32}", scope["budget"])
            or not isinstance(scope["adapter"], str) or not scope["adapter"]
            or not isinstance(scope["destination"], str) or not _DIGEST.fullmatch(scope["destination"])
            or type(scope["max_bytes"]) is not int or scope["max_bytes"] != guarded_reply_limit(config)):
        raise ValueError("Invalid recorded Darwin parent spending scope.")
    quote = scope["quote"]
    if (not isinstance(quote, dict) or quote.keys() != {
            "provider", "model", "price_revision", "input_limit", "output_limit", "input_nusd", "output_nusd",
            "configured_instance",
        } or (quote["provider"], quote["model"], quote["configured_instance"]) != (scope["adapter"], route.model, route.provider)
            or not isinstance(quote["price_revision"], str) or not _DIGEST.fullmatch(quote["price_revision"])
            or any(type(quote[k]) is not int or quote[k] < 0 for k in ("input_limit", "output_limit", "input_nusd", "output_nusd"))
            or not quote["input_limit"] or not quote["output_limit"]):
        raise ValueError("Invalid recorded Darwin parent spending tariff.")
    if "pool" in scope:
        if "input_limit_failover" in scope and (scope["input_limit_failover"] is not True or not phase_input_limit(config)):
            raise ValueError("Guarded Darwin input fallback requires a recorded input cap.")
        pool = _pool(scope)
        scopes = scope["pool_provider_scopes"]
        if (not pool.destination_bindings() or not isinstance(scopes, dict)
                or scopes.keys() != {offer["instance"] for offer in pool.offers}
                or any(not isinstance(pin, str) or not _DIGEST.fullmatch(pin) for pin in scopes.values())
                or not isinstance(scope["routing_settings"], str) or not _DIGEST.fullmatch(scope["routing_settings"])
                or type(scope["pool_output_limit"]) is not int or any(
                    offer["quote"]["output_limit"] > scope["pool_output_limit"] for offer in pool.offers
                ) or _offer_scope(pool.offers[0]) != {k: scope[k] for k in ("adapter", "destination", "quote")}):
            raise ValueError("Invalid recorded Darwin parent pool scope.")


def _pool(scope):
    record = scope["pool"]
    name = record.get("name") if isinstance(record, dict) else None
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid recorded Darwin parent pool.")
    return CodingPool.from_record(name, record)


def _offer_scope(offer):
    return {"adapter": offer["provider"], "destination": offer["destination_revision"], "quote": offer["quote"]}


def _route_scope(scope, binding):
    return _offer_scope(scope["pool"]["offers"][binding["offer"]]) if "pool" in scope else scope


def _charge_key(turn, number):
    return uuid5(NAMESPACE_URL, f"wairu:darwin-parent:{turn}:{number}").hex


def validate_parent_attempt(recording, binding, row):
    scope = recording.opening.get(PARENT_SPEND)
    fields = {"number", "key", "phase", "input", "iteration"}
    if scope is None or not isinstance(binding, dict):
        raise ValueError("Missing recorded Darwin parent model authority.")
    if "pool" in scope:
        fields |= {"offer", "options", "phase_input"}
        if (type(index := binding.get("offer")) is not int or not 0 <= index < len(scope["pool"]["offers"])
                or not isinstance(binding.get("options"), dict) or not isinstance(binding.get("phase_input"), str)
                or not _DIGEST.fullmatch(binding["phase_input"])):
            raise ValueError("Invalid recorded Darwin parent pool attempt.")
    selected = _route_scope(scope, binding)
    if (binding.keys() != fields
            or type(binding["number"]) is not int or binding["number"] != len(recording.attempts) + 1
            or binding["key"] != _charge_key(recording.writer.id, binding["number"])
            or not isinstance(binding["input"], str) or not _DIGEST.fullmatch(binding["input"])
            or type(binding["iteration"]) is not int or binding["iteration"] < 0
            or not isinstance(binding["phase"], str) or row.get("phase") != binding["phase"].replace(".", "_")
            or row.get("number") != binding["number"]
            or row.get("outcome") != "started"
            or (row.get("provider"), row.get("model"), row.get("configured_instance")) != (
                selected["adapter"], selected["quote"]["model"], selected["quote"]["configured_instance"],
            )):
        raise ValueError("Invalid recorded Darwin parent model attempt.")


def validate_parent_rejection(recording, rejection, recent):
    number = recent.get("number")
    if (
        "pool" not in recording.opening.get(PARENT_SPEND, {}) or number not in recording.parent_attempts
        or number in recording.parent_rejections or recent.get("outcome") not in {"failed", "interrupted", "unconfirmed"}
        or not isinstance(rejection, dict) or rejection.keys() not in ({"number", "status"}, {"number", "status", "until_ms"})
        or type(rejection["number"]) is not int or rejection["number"] != number or rejection["status"] != 429
        or ("until_ms" in rejection and (
            type(rejection["until_ms"]) is not int or not 0 < rejection["until_ms"] <= MAX_POOL_COOLDOWN_MS
        ))
    ):
        raise ValueError("Invalid recorded Darwin parent pool rejection.")
    return number


def _parent_cooldown_deadlines(recording):
    deadlines = {}
    for number, rejection in recording.parent_rejections.items():
        if (deadline := rejection.get("until_ms")) is not None:
            target = parent_pool_attempt_target(recording, number)
            deadlines[target] = max(deadline, deadlines.get(target, 0))
    return deadlines


def parent_pool_attempt_target(recording, number):
    route = _route_scope(recording.opening[PARENT_SPEND], recording.parent_attempts[number])
    quote = route["quote"]
    return f"{route['adapter']}:{quote['model']}#{quote['configured_instance']}"


def parent_pool_cooldown_status(recording):
    if not recording.pending:
        return {}
    pool = recording.opening.get(PARENT_SPEND, {}).get("pool")
    return cooldown_status(_parent_cooldown_deadlines(recording), len(pool["offers"])) if pool else {}


def parent_pool_operator_status(recording):
    status = parent_pool_cooldown_status(recording)
    if offer := recording.pool_retry_offer():
        status["pool_phase_retry_attempts"] = offer
    if retry := recording.pending_pool_retry:
        status["pool_retry_authorization"] = retry
    return status


def pool_retry_candidates(recording):
    """Identify a complete walk that received only confirmed rate limits."""
    pool = recording.opening.get(PARENT_SPEND, {}).get("pool")
    if not pool or not recording.pending:
        return []
    latest = len(recording.parent_attempts)
    first = latest - len(pool["offers"]) + 1
    if first <= recording.parent_phase_anchor:
        return []
    numbers = list(range(first, latest + 1))
    if any(number in recording.pool_retried_attempts
           or "until_ms" not in recording.parent_rejections.get(number, {}) for number in numbers):
        return []
    bindings = [recording.parent_attempts[number] for number in numbers]
    if (len({item["offer"] for item in bindings}) != len(numbers)
            or len({(item["phase"], item["iteration"], item["phase_input"]) for item in bindings}) != 1):
        return []
    return numbers


def check_pool_rejection(db, recording, binding):
    scope = recording.opening[PARENT_SPEND]
    charge = _ledger(recording)._dispatched_attempt(db, scope["budget"], _owner(recording), binding["key"])
    if ("pool" not in scope or charge["state"] != "unknown" or charge["amount"] is not None
            or json.loads(charge["quote"]) != _route_scope(scope, binding)["quote"]
            or json.loads(charge["receipt"] or "null") != {"usage": None, "model": None}
            or (_has_table(db, _PROOFS) and db.execute(
                "SELECT 1 FROM darwin_guarded_replies WHERE turn=? AND number=?", (recording.writer.id, binding["number"]),
            ).fetchone())):
        raise ValueError("The recorded Darwin pool rejection has no matching unresolved charge.")


def discard_parent_replies(db, turn, through=None):
    if _has_table(db, _PROOFS):
        db.execute("DELETE FROM darwin_guarded_replies WHERE turn=? AND (? IS NULL OR number<=?)", (turn, through, through))


def _ledger(recording):
    return BudgetLedger(recording.writer.journal, recording.writer.workspace)


def _owner(recording):
    return f"darwin-parent/{recording.writer.id}"


def _reply_identity(recording, binding, proof):
    return contract_digest({"turn": recording.writer.id, "scope": recording.opening[PARENT_SPEND],
                            "binding": binding, "proof": proof})


def _allows_native_input(recording, estimate):
    return (valid_native_input(estimate) and estimate["exchange"] == 1
            and native_context_receipts(recording.opening.get("darwin_config", {})))


def _read_reply(recording, ledger, binding):
    scope = recording.opening[PARENT_SPEND]
    route = _route_scope(scope, binding)
    owner = _owner(recording)
    with ledger.journal.transaction() as db:
        db.execute("BEGIN")
        state = ledger.attempt_state_in(db, scope["budget"], owner, binding["key"])
        row = db.execute("SELECT proof,digest FROM darwin_guarded_replies WHERE turn=? AND number=?",
                         (recording.writer.id, binding["number"])).fetchone() if _has_table(db, _PROOFS) else None
        if row is None:
            return state, None, None
        proof = json.loads(row["proof"])
        charge = ledger._dispatched_attempt(db, scope["budget"], owner, binding["key"])
        if (not isinstance(proof, dict) or row["digest"] != _reply_identity(recording, binding, proof)
                or json.loads(charge["quote"]) != route["quote"]
                or proof.get("destination_revision") != route["destination"]
                or not isinstance(request := proof.get("request_sha256"), str) or not _DIGEST.fullmatch(request)
                or not isinstance(response := proof.get("response_json"), str) or len(response) > scope["max_bytes"]
                or ("native_input" in proof and not _allows_native_input(recording, proof["native_input"]))):
            raise ValueError("The saved reply differs from its original native request.")
        return state, json.loads(response), proof.get("native_input")


async def _confirm_reply(guard, binding, quote, reply, *, settle):
    from llmcore.routing.reservations import reported_token_counts

    usage = reported_token_counts(reply) if isinstance(reply, dict) else None
    model = quote["model"]
    if usage is None or reply.get("model") != model:
        raise ValueError("The saved reply has no matching provider usage.")
    if settle:
        await guard.finish(binding["key"], usage=usage, model=model)
    await guard.require_settled(attempt=binding["key"], model=model, quote=quote, **usage)


async def _settle_retained_reply(recording, ledger, binding, quote):
    state, reply, native_input = await asyncio.to_thread(_read_reply, recording, ledger, binding)
    guard = await asyncio.to_thread(ledger.bind, recording.opening[PARENT_SPEND]["budget"], _owner(recording))
    await _confirm_reply(guard, binding, quote, reply, settle=state in {"started", "unknown"})
    return reply, native_input


def _settlement_check(recording, ledger, binding, reply):
    from llmcore.routing.reservations import reported_token_counts

    scope = recording.opening[PARENT_SPEND]
    quote = _route_scope(scope, binding)["quote"]
    return partial(ledger.check_settled, budget=scope["budget"], owner=_owner(recording),
                   attempt=binding["key"], model=quote["model"], usage=reported_token_counts(reply), quote=quote)


def _repair_bindings(recording, ledger, wire):
    """Verify the tool-free repair and any earlier refused offers in the same phase."""
    scope = recording.opening[PARENT_SPEND]
    attempts = [b for n, b in recording.parent_attempts.items() if n > recording.parent_phase_anchor]
    if not attempts or attempts[-1]["phase"] != _REPAIR_PHASE:
        return None

    def digest(route, options):
        quote = route["quote"]
        return provider_request_digest(route["adapter"], quote["configured_instance"], quote["model"],
                                       _REPAIR_PHASE, options)

    origin = digest(scope, wire)
    with ledger.journal.transaction() as db:
        db.execute("BEGIN")
        for binding in attempts:
            route = _route_scope(scope, binding)
            if (binding["phase"] != _REPAIR_PHASE or binding["iteration"] != 0
                    or origin != binding.get("phase_input", binding["input"])
                    or digest(route, {**binding.get("options", {}), **wire}) != binding["input"]):
                raise ValueError("The saved reply differs from its original Darwin response correction.")
            if binding is attempts[-1]:
                return binding
            number = binding["number"]
            if number in recording.parent_rejections:
                check_pool_rejection(db, recording, binding)
            elif scope.get("input_limit_failover") and number in recording.input_preflights:
                if (ledger.attempt_state_in(db, scope["budget"], _owner(recording), binding["key"]) is not None
                        or db.execute("SELECT 1 FROM darwin_guarded_replies WHERE turn=? AND number=?",
                                      (recording.writer.id, number)).fetchone()):
                    raise ValueError("A local Darwin correction refusal has an unexpected provider admission.")
            else:
                return None


async def recover_retained_parent_repair(recording, wire, check_reply):
    """Commit the checked tool-free correction with its original attempt and charge."""
    from wairu.sessions.darwin_stream import DarwinStop, DarwinUsage

    attempt = await asyncio.to_thread(parent_recovery_status, recording)
    if not attempt or not attempt["reply_saved"] or attempt["phase"] != _REPAIR_PHASE:
        return
    ledger = _ledger(recording)
    binding = await asyncio.to_thread(_repair_bindings, recording, ledger, wire)
    if binding is None:
        return
    scope = recording.opening[PARENT_SPEND]
    route = _route_scope(scope, binding)
    quote = route["quote"]
    reply, native_input = await _settle_retained_reply(recording, ledger, binding, quote)
    extra = await check_reply(reply)
    observed = DarwinUsage().observe(route["adapter"], quote["model"], reply,
                                     instance=quote["configured_instance"], phase=_REPAIR_PHASE)
    if native_input is not None and recording.attempts[binding["number"]]["outcome"] == "started":
        observed["native_input"] = native_input
    try:
        await recording.model_attempts().finish(binding["number"], observed, extra=extra, recovering=True,
                                                before_insert=_settlement_check(recording, ledger, binding, reply))
    except DarwinStop as exc:
        raise ValueError(exc.detail or exc.reason) from None


async def recover_retained_parent_usage(recording):
    """Settle a saved phase under the caller's turn claim before provider startup."""
    attempt = await asyncio.to_thread(parent_recovery_status, recording)
    if not attempt or not attempt["reply_saved"] or attempt["charge_state"] not in {"started", "unknown"}:
        return
    binding = recording.parent_attempts[attempt["number"]]
    scope = recording.opening[PARENT_SPEND]
    quote = _route_scope(scope, binding)["quote"]
    await _settle_retained_reply(recording, _ledger(recording), binding, quote)


def parent_usage_in(db, recording, numbers):
    """Read exact turn holds and the selected request states in the report's snapshot."""
    if (scope := recording.opening.get(PARENT_SPEND)) is None:
        return None, {}
    ledger, owner, budget = _ledger(recording), _owner(recording), scope["budget"]
    balance = {"budget_id": budget, "unit": "nanoUSD", **ledger.recovery_balance_in(db, budget, owner)}
    attempts = {number: ledger.attempt_state_in(db, budget, owner, binding["key"])
                for number in numbers if (binding := recording.parent_attempts.get(number)) is not None}
    return balance, attempts


def parent_recovery_status(recording, *, pin_cursor=False):
    """Project recovery from the last pending phase without reading response data."""
    if PARENT_SPEND not in recording.opening or len(recording.parent_attempts) <= recording.parent_phase_anchor:
        return None
    ledger = _ledger(recording)
    binding = recording.parent_attempts[len(recording.parent_attempts)]
    with ledger.journal.transaction() as db:
        db.execute("BEGIN")
        if pin_cursor:
            writer = recording.writer
            row = db.execute("SELECT tail FROM streams WHERE id=? AND workspace=? AND category=?",
                             (writer.id, writer.workspace, writer.category)).fetchone()
            if row is None or row["tail"] != writer.tail:
                return None
        state = ledger.attempt_state_in(db, recording.opening[PARENT_SPEND]["budget"], _owner(recording), binding["key"])
        saved = _has_table(db, _PROOFS) and db.execute(
            "SELECT 1 FROM darwin_guarded_replies WHERE turn=? AND number=?", (recording.writer.id, binding["number"]),
        ).fetchone() is not None
    scope = recording.opening[PARENT_SPEND]
    route = _route_scope(scope, binding)
    return {"number": binding["number"], "phase": binding["phase"], "charge_state": state, "reply_saved": saved,
            "model": route["quote"]["model"], "instance": route["quote"]["configured_instance"],
            **({"offer": binding["offer"], "rejected_before_reply": binding["number"] in recording.parent_rejections}
               if "pool" in scope else {}),
            **({"local_input_refused": True} if scope.get("input_limit_failover") and binding["number"] in recording.input_preflights
               else {})}


def _quote_route(client, provider, model, cap, stream):
    from llmcore.routing.reservations import SpendQuote

    if find_spec("llmcore.routing.verified_chat") is None:
        raise ValueError("The installed llmcore lacks verified guarded reply retention.")
    target = f"{provider}:{model}#{provider}"
    selected = client.preview_chat_target(target, guarded_output_tokens=cap, guarded_stream=stream)
    destination = client.preview_chat_destination(target)
    if (not destination.revision or selected.instance != provider or selected.model != model
            or destination.provider != selected.provider):
        raise ValueError("Guarded Darwin requires an exact native Chat Completions destination.")
    card = client.get_chat_tariff_card(client.get_provider(provider), model)
    quote = SpendQuote.from_card(selected.provider, model, card, cap)
    # Require a usage proof even on a direct route, as for a pinned pool offer.
    return {"adapter": selected.provider, "destination": destination.revision,
            "quote": {**asdict(quote), "configured_instance": provider}}


def prepare_parent_spend(client, recording, route, budget, config, *, stream):
    guard = _ledger(recording).bind(budget, _owner(recording))
    scope = {"budget": budget, **_quote_route(client, route.provider, route.model, guard.output_limit, stream),
             "max_bytes": guarded_reply_limit(config)}
    validate_parent_spend(scope, route, config)
    return scope


def parent_pool_anchor(config, name):
    from llmcore.routing.pools import Pool

    pools = config.get("routing.pools", {})
    raw = pools.get(name) if isinstance(pools, dict) else None
    if raw is None:
        raise ValueError("Unknown guarded Darwin parent pool.")
    target = Pool.from_config(name, raw).targets[0]
    if not target.model:
        raise ValueError("The first guarded Darwin parent pool member needs an explicit model.")
    return target.instance or target.provider, target.model


def prepare_parent_pool(client, recording, route, budget, config, *, stream, name):
    if not callable(getattr(client.routing, "execute_prepared_guarded_pool", None)):
        raise ValueError("The installed llmcore cannot recover a guarded pool over prepared Darwin phases.")
    guard = _ledger(recording).bind(budget, _owner(recording))
    pool = CodingPool.preview(client, name, guard.output_limit, bind_destinations=True, stream=stream)
    settings = client.routing.settings()
    scope = {"budget": budget, **_offer_scope(pool.offers[0]), "pool": asdict(pool),
             "max_bytes": guarded_reply_limit(config), "pool_output_limit": guard.output_limit,
             "pool_provider_scopes": _provider_scopes(client, pool),
             "routing_settings": contract_digest(settings)}
    if (phase_input_limit(config) and settings.get("reroute_on_context_overflow")
            and getattr(client.routing, "supports_prepared_input_failover", False)):
        scope["input_limit_failover"] = True
    validate_parent_spend(scope, route, config)
    return scope


def _provider_scopes(client, pool):
    from wairu.repl.model_catalog import provider_config_scope

    return {offer["instance"]: provider_config_scope(client, offer["instance"]) for offer in pool.offers}


class DarwinParentSpending:
    def __init__(self, client, recording, *, provider, model, stream):
        from llmcore.routing.reservations import SpendQuote

        self._client = client
        self._recording = recording
        self._ledger = _ledger(recording)
        self._scope = recording.opening[PARENT_SPEND]
        self._writer = recording.writer
        self._quote = SpendQuote(**self._scope["quote"])
        self.pool = _pool(self._scope) if "pool" in self._scope else None
        self.input_limit_failover = self._scope.get("input_limit_failover", False)
        cap = self._scope.get("pool_output_limit", self._quote.output_limit)
        self._guard = self._ledger.bind(self._scope["budget"], _owner(recording), output_limit=cap)
        if self.pool is not None:
            if not callable(getattr(client.routing, "execute_prepared_guarded_pool", None)):
                raise ValueError("The installed llmcore cannot recover the recorded Darwin parent pool.")
            if self.input_limit_failover and not getattr(client.routing, "supports_prepared_input_failover", False):
                raise ValueError("The installed llmcore cannot recover the recorded Darwin input fallback.")
            self.pool.require_current(client, cap, stream=stream)
            if (self._scope["pool_provider_scopes"] != _provider_scopes(client, self.pool)
                    or self._scope["routing_settings"] != contract_digest(client.routing.settings())):
                raise ValueError("The guarded Darwin parent pool provider configuration or resolved routing settings changed.")
        elif any(self._scope[k] != v for k, v in _quote_route(client, provider, model, cap, stream).items()):
            raise ValueError("The recorded Darwin parent route, destination or tariff changed.")
        with self._writer.journal.transaction() as db:
            db.execute("BEGIN")
            self._replay = deque(binding for number, binding in recording.parent_attempts.items()
                                 if number > recording.parent_phase_anchor and (
                                     recording.attempts[number]["outcome"] in ("started", "unconfirmed", "completed")
                                     or (self.input_limit_failover and number in recording.input_preflights)
                                     or self._ledger.attempt_state_in(db, self._scope["budget"], self._guard.owner, binding["key"])
                                     is not None
                                 ))
        self.schedule = None
        self._last_served = None
        if self.pool is not None:
            for number, binding in reversed(recording.parent_attempts.items()):
                if number <= recording.parent_phase_anchor and self.already_completed(binding):
                    self._last_served = self.route(binding)[1:]
                    break

    async def bind_schedule(self):
        from wairu.sessions.swarm_scheduling import RouteScheduler, shared_model_schedule

        if self.pool is not None:
            scheduler = RouteScheduler(self._writer.journal, self._writer.workspace)
            configured = await asyncio.to_thread(lambda: any(scheduler.has_configured_limits((offer["instance"], offer["model"]))
                                                               for offer in self.pool.offers))
            if configured or self._recording.parent_attempts:
                await self._writer.journal.run_write(scheduler.start_generation, self._writer.id, self._writer.tail,
                                                       recover_existing=True)
            if configured:
                self.schedule = scheduler.bind(self._writer.id, self._writer.tail, 1, float("inf"), shared_only=True)
            return
        self.schedule = await shared_model_schedule(self._writer, self._quote.configured_instance, self._quote.model,
                                                    float("inf"), recovering=bool(self._recording.parent_attempts))

    @property
    def pending_replay(self):
        return bool(self._replay)

    @property
    def next_steering(self):
        return self._recording.parent_steering.get(self._replay[0]["number"]) if self._replay else None

    def route(self, binding):
        selected = _route_scope(self._scope, binding)
        return selected["adapter"], selected["quote"]["configured_instance"], selected["quote"]["model"]

    def provider(self, instance):
        return self._client.get_provider(instance)

    def output_limit(self, binding):
        return _route_scope(self._scope, binding)["quote"]["output_limit"]

    def check_input_refusal(self, binding, db):
        if self._ledger.attempt_state_in(db, self._scope["budget"], self._guard.owner, binding["key"]) is not None:
            raise ValueError("A local Darwin input refusal cannot have a spending admission.")

    async def stop_input_fallback(self, refusal):
        proof = self._recording.last_input_preflight()
        if proof is None or proof["rejection"] != refusal:
            raise ValueError("The Darwin input fallback did not end at its saved refusal.")
        latest = self._recording.require_pool_input_exhaustion(proof["attempt"])
        await self._recording.checkpoint(session_id=self._recording.session_id,
                                         extra={POOL_INPUT_EXHAUSTED: proof["attempt"]},
                                         before_insert=partial(self.check_input_refusal, latest))

    def already_completed(self, binding):
        return self._recording.attempts[binding["number"]]["outcome"] == "completed"

    def require_replayed(self):
        from wairu.sessions.darwin_stream import DarwinStop

        if self.pending_replay:
            raise DarwinStop("guarded_parent_changed", "The cycle did not reach its remaining saved native replies.")

    def binding(self, number, adapter, instance, model, phase, wire, iteration, *, offer=None, options=None):
        from wairu.sessions.darwin_stream import DarwinStop

        if (adapter, instance, model) != (self._scope["adapter"], self._quote.configured_instance, self._quote.model):
            raise DarwinStop("guarded_parent_changed", "The native phase resolved to a different guarded route.")
        if not (digest := provider_request_digest(adapter, instance, model, phase, wire)):
            raise DarwinStop("guarded_parent_changed", "The native phase input cannot be fingerprinted.")
        result = {"number": number, "key": _charge_key(self._writer.id, number),
                  "phase": phase, "input": digest, "iteration": iteration}
        if offer is not None:
            provider, selected_instance, selected_model = self.route({"offer": offer})
            provider_wire = self.offer_wire(offer, wire, options, phase=phase)
            exact = provider_request_digest(provider, selected_instance, selected_model, phase, provider_wire)
            if exact is None:
                raise DarwinStop("guarded_parent_changed", "The selected pool member's native phase cannot be fingerprinted.")
            result.update(offer=offer, options=options, phase_input=digest, input=exact)
        return result

    def offer_wire(self, offer, wire, options, *, phase):
        _, instance, model = self.route({"offer": offer})
        adapter = self._client.get_provider(instance)
        if wire.get("stream") and callable(receipt := getattr(adapter, "stream_receipt_options", None)):
            wire = {**receipt(), **wire}
        resolved = {**options, **wire}
        if (phase == "think" and resolved.get("tools")
                and self._recording.opening["darwin_config"].get("single_native_proposal") is True):
            from llmcore.agents.cognitive.phases.think import single_native_proposal_options

            resolved.pop("parallel_tool_calls", None)
            resolved.update(single_native_proposal_options(adapter, model))
        return resolved

    def check_pool_retry(self):
        from wairu.sessions.darwin_stream import DarwinStop

        if self._recording.pool_retry_offer():
            raise DarwinStop("pool_phase_retry_required")
        if "pool_retry_at_ms" in parent_pool_cooldown_status(self._recording):
            raise DarwinStop("pool_cooling_down")

    async def dispatch_pool(self, wire, runner, *, rejected, input_rejections):
        from llmcore.providers.base import adapter_name
        from llmcore.routing.models import RoutingRequest
        from llmcore.routing.reservations import SpendError

        from wairu.sessions.saved_commands import approval_evidence_allowed

        messages = tuple(message.model_dump(mode="json", include={"role", "content", "tool_call_id", "tool_calls"})
                         for message in wire["context"])
        request = RoutingRequest(messages=messages, session_id=self._recording.session_id,
                                 tools=tuple(tool.name for tool in wire.get("tools") or ()))

        async def select(provider, target, params):
            instance = target.instance or target.provider
            offer = self.pool.offer({"provider": adapter_name(provider), "instance": instance, "model": target.model})
            if self._client.get_provider(instance) is not provider:
                raise SpendError("The selected pool adapter differs from the recorded instance.")
            if params.keys() & {"model", "context", "stream", "tools", "tool_choice", "guarded_attempt", "http_capture",
                                "disable_sdk_retries", "context_recovery", "before_dispatch", "schedule", "observations",
                                "deferred_stream_open", "scheduled_request", "observed_context", "instance"}:
                raise SpendError("Pool parameters cannot change host-owned Darwin dispatch controls.")
            options = json.loads(json.dumps(params, sort_keys=True, allow_nan=False))
            if not approval_evidence_allowed(self._client, options):
                raise SpendError("The resolved pool parameters cannot be retained privately.")
            return await runner(self.pool.offers.index(offer), options)

        routing = self._client.routing
        schedule = ({"request_schedule": self.schedule}
                    if self.schedule is not None and getattr(routing, "supports_prepared_pool_schedule", False)
                    else {})
        result = await routing.execute_prepared_guarded_pool(
            self.pool.name, request, select, rejected_members=tuple(rejected), served_member=self._last_served,
            **({"input_limit_failover": True, "input_rejections": tuple(input_rejections)} if self.input_limit_failover else {}),
            **self._cooldown_options(),
            **schedule,
        )
        return result.value

    def _cooldown_options(self):
        deadlines = _parent_cooldown_deadlines(self._recording)
        if not deadlines:
            return {}
        if not getattr(self._client.routing, "supports_prepared_pool_cooldowns", False):
            from llmcore.routing.reservations import SpendError

            raise SpendError("The installed llmcore cannot restore the recorded Darwin pool cooldowns.")
        return {"expected_destinations": self.pool.destination_bindings(), "cooldown_deadlines": deadlines}

    def rejection(self, binding, failure):
        from llmcore.routing.reservations import pooled_fallback_error

        if self.pool is None or pooled_fallback_error(failure) is None:
            return None
        record = {"number": binding["number"], "status": 429}
        retry_at = getattr(self._client.routing, "guarded_pool_retry_at_ms", None)
        if callable(retry_at) and (deadline := retry_at(failure)) is not None:
            record["until_ms"] = deadline
        return record

    def attempt(self, binding, *, read_native_input=None):
        from llmcore.routing.reservations import GuardedAttempt, SpendQuote
        from llmcore.routing.verified_chat import VerifiedChatCapture

        async def retain(key, proof):
            saved = asdict(proof)
            if read_native_input is not None and _allows_native_input(self._recording, estimate := read_native_input()):
                saved["native_input"] = estimate
            await self._writer.journal.run_write(self._save, binding, key, saved)

        route = _route_scope(self._scope, binding)
        return GuardedAttempt(self._guard, SpendQuote(**route["quote"]), completion_key=binding["key"],
                              expected_destination_revision=route["destination"],
                              verified_chat_capture=VerifiedChatCapture(self._scope["max_bytes"], retain))

    def _save(self, binding, key, proof):
        from wairu.sessions.saved_commands import approval_evidence_allowed

        route = _route_scope(self._scope, binding)
        if (key != binding["key"] or proof["destination_revision"] != route["destination"]
                or self._writer.journal.path.stat().st_mode & 0o077
                or not approval_evidence_allowed(self._client, json.loads(proof["response_json"]))):
            raise ValueError("The native reply cannot be retained privately under its original request.")
        with self._writer.journal.transaction(write=True, timeout=self._guard.settlement_wait_seconds) as db:
            row = self._ledger._dispatched_attempt(db, self._scope["budget"], self._guard.owner, key)
            if row["state"] != "started" or json.loads(row["quote"]) != route["quote"]:
                raise ValueError("The native reply does not match its admitted charge.")
            db.execute("""CREATE TABLE IF NOT EXISTS darwin_guarded_replies (
                turn TEXT NOT NULL REFERENCES streams(id) ON DELETE CASCADE, number INTEGER NOT NULL,
                proof TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(turn, number))""")
            db.execute("INSERT INTO darwin_guarded_replies VALUES (?,?,?,?)",
                       (self._writer.id, binding["number"], json.dumps(proof), _reply_identity(self._recording, binding, proof)))

    def _read(self, binding):
        return _read_reply(self._recording, self._ledger, binding)

    def settlement_check(self, binding, response):
        return _settlement_check(self._recording, self._ledger, binding, response)

    def check_rejection(self, binding, db):
        check_pool_rejection(db, self._recording, binding)

    def _verify_rejection(self, binding):
        with self._writer.journal.transaction() as db:
            db.execute("BEGIN")
            self.check_rejection(binding, db)

    async def confirmed(self, binding, *, recover):
        from wairu.sessions.darwin_stream import DarwinStop

        try:
            quote = _route_scope(self._scope, binding)["quote"]
            state, reply, native_input = await asyncio.to_thread(self._read, binding)
            if reply is None:
                if state is None and recover and not self.already_completed(binding):
                    return None, None
                raise ValueError("A guarded provider reply could not be confirmed from its saved receipt.")
            await _confirm_reply(self._guard, binding, quote, reply, settle=recover and state in {"started", "unknown"})
            if self.pool is not None:
                self._last_served = self.route(binding)[1:]
            return reply, native_input
        except ValueError as exc:
            raise DarwinStop("guarded_reply_unconfirmed", str(exc)) from None

    async def recover(self, adapter, instance, model, phase, wire, iteration, *, steering=None):
        from llmcore.context.recovery import LocalInputLimitRejection

        from wairu.sessions.darwin_stream import DarwinStop

        rejected = []
        input_rejections = []
        while self._replay:
            binding = self._replay[0]
            number = binding["number"]
            if steering is not None and self._recording.parent_steering.get(number) != steering.receipt(number, phase):
                raise DarwinStop("steering_changed", "The saved guarded attempts disagree on their original steering.")
            if binding != self.binding(number, adapter, instance, model, phase, wire, iteration,
                                       offer=binding.get("offer"), options=binding.get("options")):
                raise DarwinStop("guarded_parent_changed", "The rebuilt Darwin phase differs from its recorded input.")
            if self.input_limit_failover and (proof := self._recording.input_preflights.get(number)):
                state, reply, _ = await asyncio.to_thread(self._read, binding)
                if state is not None or reply is not None:
                    raise DarwinStop("guarded_parent_changed", "A local input refusal has an unexpected provider admission.")
                input_rejections.append(LocalInputLimitRejection(**proof["rejection"]))
                self._replay.popleft()
                continue
            if number not in self._recording.parent_rejections:
                response, native_input = await self.confirmed(binding, recover=True)
                self._replay.popleft()
                # A phase that already wrote its outcome cannot record a second input sample.
                if self._recording.attempts[number]["outcome"] != "started":
                    native_input = None
                return binding, response, native_input, rejected, input_rejections
            await asyncio.to_thread(self._verify_rejection, binding)
            if number not in self._recording.pool_retried_attempts:
                _, selected_instance, selected_model = self.route(binding)
                rejected.append((selected_instance, selected_model))
            self._replay.popleft()
        return None, None, None, rejected, input_rejections
