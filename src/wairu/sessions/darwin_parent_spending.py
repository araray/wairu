"""Bind recorded Darwin model phases to the workspace spending ledger."""

import asyncio
import json
import re
from collections import deque
from dataclasses import asdict
from functools import partial
from importlib.util import find_spec
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.darwin_retry import provider_request_digest
from wairu.sessions.journal import contract_digest
from wairu.sessions.spending import BudgetLedger, _has_table

PARENT_SPEND = "darwin_parent_spend"
PARENT_ATTEMPT = "darwin_parent_attempt"
_PROOFS = "darwin_guarded_replies"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def guarded_reply_limit(config):
    limit = config.get("headless_guarded_reply_bytes", 2097152)
    if type(limit) is not int or not 0 < limit < 2**31:
        raise ValueError("[wairu.darwin].headless_guarded_reply_bytes must be a positive 32-bit integer.")
    return limit


def validate_parent_spend(scope, route, config):
    if (not isinstance(scope, dict) or scope.keys() != {"budget", "adapter", "destination", "quote", "max_bytes"}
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


def _charge_key(turn, number):
    return uuid5(NAMESPACE_URL, f"wairu:darwin-parent:{turn}:{number}").hex


def validate_parent_attempt(recording, binding, row):
    scope = recording.opening.get(PARENT_SPEND)
    if (scope is None or not isinstance(binding, dict) or binding.keys() != {"number", "key", "phase", "input", "iteration"}
            or type(binding["number"]) is not int or binding["number"] != len(recording.attempts) + 1
            or binding["key"] != _charge_key(recording.writer.id, binding["number"])
            or not isinstance(binding["input"], str) or not _DIGEST.fullmatch(binding["input"])
            or type(binding["iteration"]) is not int or binding["iteration"] < 0
            or not isinstance(binding["phase"], str) or row.get("phase") != binding["phase"].replace(".", "_")
            or row.get("number") != binding["number"]
            or row.get("outcome") != "started"
            or (row.get("provider"), row.get("model"), row.get("configured_instance")) != (
                scope["adapter"], scope["quote"]["model"], scope["quote"]["configured_instance"],
            )):
        raise ValueError("Invalid recorded Darwin parent model attempt.")


def discard_parent_replies(db, turn, through=None):
    if _has_table(db, _PROOFS):
        db.execute("DELETE FROM darwin_guarded_replies WHERE turn=? AND (? IS NULL OR number<=?)", (turn, through, through))


def _ledger(recording):
    return BudgetLedger(recording.writer.journal, recording.writer.workspace)


def _owner(recording):
    return f"darwin-parent/{recording.writer.id}"


def parent_recovery_status(recording):
    """Project recovery from the last pending phase without reading response data."""
    if PARENT_SPEND not in recording.opening or len(recording.parent_attempts) <= recording.parent_phase_anchor:
        return None
    ledger = _ledger(recording)
    binding = recording.parent_attempts[len(recording.parent_attempts)]
    with ledger.journal.transaction() as db:
        db.execute("BEGIN")
        state = ledger.attempt_state_in(db, recording.opening[PARENT_SPEND]["budget"], _owner(recording), binding["key"])
        saved = _has_table(db, _PROOFS) and db.execute(
            "SELECT 1 FROM darwin_guarded_replies WHERE turn=? AND number=?", (recording.writer.id, binding["number"]),
        ).fetchone() is not None
    return {"number": binding["number"], "phase": binding["phase"], "charge_state": state, "reply_saved": saved}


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


class DarwinParentSpending:
    def __init__(self, client, recording, *, provider, model, stream):
        from llmcore.routing.reservations import SpendQuote

        self._client = client
        self._recording = recording
        self._ledger = _ledger(recording)
        self._scope = recording.opening[PARENT_SPEND]
        self._writer = recording.writer
        self._quote = SpendQuote(**self._scope["quote"])
        self._guard = self._ledger.bind(self._scope["budget"], _owner(recording), output_limit=self._quote.output_limit)
        if any(self._scope[k] != v for k, v in _quote_route(client, provider, model, self._guard.output_limit, stream).items()):
            raise ValueError("The recorded Darwin parent route, destination or tariff changed.")
        with self._writer.journal.transaction() as db:
            db.execute("BEGIN")
            self._replay = deque(binding for number, binding in recording.parent_attempts.items()
                                 if number > recording.parent_phase_anchor and (
                                     recording.attempts[number]["outcome"] in ("started", "unconfirmed", "completed")
                                     or self._ledger.attempt_state_in(db, self._scope["budget"], self._guard.owner, binding["key"])
                                     is not None
                                 ))
        self.schedule = None

    async def bind_schedule(self):
        from wairu.sessions.swarm_scheduling import shared_model_schedule

        self.schedule = await shared_model_schedule(self._writer, self._quote.configured_instance, self._quote.model,
                                                    float("inf"), recovering=bool(self._recording.parent_attempts))

    @property
    def pending_replay(self):
        return bool(self._replay)

    @property
    def model(self):
        return self._quote.model

    def already_completed(self, binding):
        return self._recording.attempts[binding["number"]]["outcome"] == "completed"

    def require_replayed(self):
        from wairu.sessions.darwin_stream import DarwinStop

        if self.pending_replay:
            raise DarwinStop("guarded_parent_changed", "The cycle did not reach its remaining saved native replies.")

    def binding(self, number, adapter, instance, model, phase, wire, iteration):
        from wairu.sessions.darwin_stream import DarwinStop

        if (adapter, instance, model) != (self._scope["adapter"], self._quote.configured_instance, self._quote.model):
            raise DarwinStop("guarded_parent_changed", "The native phase resolved to a different guarded route.")
        if not (digest := provider_request_digest(adapter, instance, model, phase, wire)):
            raise DarwinStop("guarded_parent_changed", "The native phase input cannot be fingerprinted.")
        return {"number": number, "key": _charge_key(self._writer.id, number),
                "phase": phase, "input": digest, "iteration": iteration}

    def attempt(self, binding):
        from llmcore.routing.reservations import GuardedAttempt
        from llmcore.routing.verified_chat import VerifiedChatCapture

        async def retain(key, proof):
            await self._writer.journal.run_write(self._save, binding, key, asdict(proof))

        return GuardedAttempt(self._guard, self._quote, completion_key=binding["key"],
                              expected_destination_revision=self._scope["destination"],
                              verified_chat_capture=VerifiedChatCapture(self._scope["max_bytes"], retain))

    def _identity(self, binding, proof):
        return contract_digest({"turn": self._writer.id, "scope": self._scope, "binding": binding, "proof": proof})

    def _save(self, binding, key, proof):
        from wairu.sessions.saved_commands import approval_evidence_allowed

        if (key != binding["key"] or proof["destination_revision"] != self._scope["destination"]
                or self._writer.journal.path.stat().st_mode & 0o077
                or not approval_evidence_allowed(self._client, json.loads(proof["response_json"]))):
            raise ValueError("The native reply cannot be retained privately under its original request.")
        with self._writer.journal.transaction(write=True, timeout=self._guard.settlement_wait_seconds) as db:
            row = self._ledger._dispatched_attempt(db, self._scope["budget"], self._guard.owner, key)
            if row["state"] != "started" or json.loads(row["quote"]) != self._scope["quote"]:
                raise ValueError("The native reply does not match its admitted charge.")
            db.execute("""CREATE TABLE IF NOT EXISTS darwin_guarded_replies (
                turn TEXT NOT NULL REFERENCES streams(id) ON DELETE CASCADE, number INTEGER NOT NULL,
                proof TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(turn, number))""")
            db.execute("INSERT INTO darwin_guarded_replies VALUES (?,?,?,?)",
                       (self._writer.id, binding["number"], json.dumps(proof), self._identity(binding, proof)))

    def _read(self, binding):
        with self._writer.journal.transaction() as db:
            db.execute("BEGIN")
            state = self._ledger.attempt_state_in(db, self._scope["budget"], self._guard.owner, binding["key"])
            row = db.execute("SELECT proof,digest FROM darwin_guarded_replies WHERE turn=? AND number=?",
                             (self._writer.id, binding["number"])).fetchone() if _has_table(db, _PROOFS) else None
            if row is None:
                return state, None
            proof = json.loads(row["proof"])
            charge = self._ledger._dispatched_attempt(db, self._scope["budget"], self._guard.owner, binding["key"])
            if (row["digest"] != self._identity(binding, proof) or json.loads(charge["quote"]) != self._scope["quote"]
                    or proof["destination_revision"] != self._scope["destination"]
                    or not _DIGEST.fullmatch(proof["request_sha256"])
                    or len(proof["response_json"]) > self._scope["max_bytes"]):
                raise ValueError("The saved reply differs from its original native request.")
            return state, json.loads(proof["response_json"])

    def settlement_check(self, binding, response):
        from llmcore.routing.reservations import reported_token_counts

        return partial(self._ledger.check_settled, budget=self._scope["budget"], owner=self._guard.owner,
                       attempt=binding["key"], model=self._quote.model, usage=reported_token_counts(response),
                       quote=self._scope["quote"])

    async def confirmed(self, binding, *, recover):
        from llmcore.routing.reservations import reported_token_counts

        from wairu.sessions.darwin_stream import DarwinStop

        try:
            state, reply = await asyncio.to_thread(self._read, binding)
            if reply is None:
                if state is None and recover and not self.already_completed(binding):
                    return None
                raise ValueError("A guarded provider reply could not be confirmed from its saved receipt.")
            usage = reported_token_counts(reply)
            if usage is None or reply.get("model") != self._quote.model:
                raise ValueError("The saved reply has no matching provider usage.")
            if recover and state in ("started", "unknown"):
                await self._guard.finish(binding["key"], usage=usage, model=self._quote.model)
            await self._guard.require_settled(attempt=binding["key"], model=self._quote.model,
                                              quote=self._scope["quote"], **usage)
            return reply
        except ValueError as exc:
            raise DarwinStop("guarded_reply_unconfirmed", str(exc)) from None

    async def recover(self, adapter, instance, model, phase, wire, iteration):
        from wairu.sessions.darwin_stream import DarwinStop

        if not self._replay:
            return None, None
        binding = self._replay[0]
        if binding != self.binding(binding["number"], adapter, instance, model, phase, wire, iteration):
            raise DarwinStop("guarded_parent_changed", "The rebuilt Darwin phase differs from its recorded input.")
        response = await self.confirmed(binding, recover=True)
        self._replay.popleft()
        return binding, response
