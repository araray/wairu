"""Reviewed pool membership and charge identity for recorded native turns."""

from __future__ import annotations

import asyncio
import re
from dataclasses import asdict, dataclass, replace

from wairu.sessions.journal import contract_digest
from wairu.sessions.spending import BudgetLedger, require_guarded_chat


def checked_destination(client, target) -> str:
    preview = getattr(client, "preview_chat_destination", None)
    if not callable(preview):
        raise ValueError("Pinned reviewer destinations require llmcore destination preview")
    destination = preview(target)
    if destination.status != "resolved" or not destination.revision:
        raise ValueError("A configured reviewer has no supported destination revision")
    return destination.revision


@dataclass(frozen=True)
class CodingPool:
    name: str
    offers: list[dict]
    policy: str

    @property
    def grant(self) -> str:
        return f"pool:{self.name}"

    def record(self) -> dict:
        return {"grant": self.grant, "pool": asdict(self)}

    @property
    def review_digest(self) -> str:
        return contract_digest(self.record())

    @classmethod
    def preview(cls, client, name, output_limit, *, bind_destinations=False, reactive=False, stream=True):
        from llmcore.exceptions import ConfigError

        if reactive:
            from wairu.sessions.reactive_compaction import require_reactive_context

            require_reactive_context(client, guarded=True, pooled=True)
            bind_destinations = True
        try:
            targets = client.preview_guarded_pool(
                name, guarded_output_tokens=output_limit, stream=stream,
                **({"context_recovery": True} if reactive else {}),
            )
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        offers = [
            {"provider": target.provider, "instance": target.instance, "model": target.model,
             "quote": asdict(quote)}
            for target, quote in targets
        ]
        pool = cls(name, offers, contract_digest({"routing": client.config.get("routing", {})}))
        return pool.bind_destinations(client) if bind_destinations else pool

    def bind_destinations(self, client):
        offers = []
        for offer in self.offers:
            target = f"{offer['provider']}:{offer['model']}#{offer['instance']}"
            offers.append({**offer, "destination_revision": checked_destination(client, target)})
        return replace(self, offers=offers)

    def offer(self, spending):
        identity = (spending.get("provider"), spending.get("instance"), spending.get("model"))
        for offer in self.offers:
            if identity == (offer["provider"], offer["instance"], offer["model"]):
                return offer
        raise ValueError("The selected provider is outside the recorded pool")

    def quote(self, spending):
        return self.offer(spending)["quote"]

    def destination_bindings(self) -> dict[str, str]:
        return {
            f"{offer['provider']}:{offer['model']}#{offer['instance']}": offer["destination_revision"]
            for offer in self.offers if "destination_revision" in offer
        }

    def require_current(self, client, output_limit, *, reactive=False, stream=True):
        if self != self.preview(
            client, self.name, output_limit,
            bind_destinations=bool(self.destination_bindings()), reactive=reactive, stream=stream,
        ):
            raise ValueError("The guarded pool membership, destinations, tariffs or routing policy changed")

    def require_spend(self, spending, completion_key):
        from llmcore.sessions.completion import pooled_spend_attempt

        self.quote(spending)
        if spending["attempt"] != pooled_spend_attempt(
            completion_key, self.name, spending["instance"], spending["model"],
        ):
            raise ValueError("The settlement belongs to a different guarded pool member or request")

    def attempt_ids(self, completion_key):
        from llmcore.sessions.completion import pooled_spend_attempt

        return [
            pooled_spend_attempt(completion_key, self.name, offer["instance"], offer["model"])
            for offer in self.offers
        ]

    @classmethod
    def from_record(cls, name, record):
        if (
            not isinstance(record, dict) or set(record) != {"name", "offers", "policy"}
            or record["name"] != name or not isinstance(record["policy"], str)
            or not isinstance(record["offers"], list) or not record["offers"]
        ):
            raise ValueError("Invalid recorded guarded pool")
        seen = set()
        has_destinations = any(isinstance(offer, dict) and "destination_revision" in offer for offer in record["offers"])
        fields = {"provider", "instance", "model", "quote"}
        if has_destinations:
            fields.add("destination_revision")
        for offer in record["offers"]:
            if not isinstance(offer, dict) or set(offer) != fields:
                raise ValueError("Invalid recorded guarded pool member")
            if has_destinations and (
                not isinstance(revision := offer["destination_revision"], str) or not re.fullmatch(r"[0-9a-f]{64}", revision)
            ):
                raise ValueError("Invalid recorded guarded pool destination")
            provider, instance, model = (offer[key] for key in ("provider", "instance", "model"))
            quote = offer["quote"]
            if (
                not all(isinstance(value, str) and value for value in (provider, instance, model))
                or (instance, model) in seen or not isinstance(quote, dict)
                or set(quote) != {"provider", "model", "configured_instance", "price_revision",
                                  "input_limit", "output_limit", "input_nusd", "output_nusd"}
                or quote.get("configured_instance") != instance or quote.get("model") != model
                or not all(isinstance(quote[k], str) and quote[k] for k in ("provider", "price_revision"))
                or not all(type(quote[k]) is int and quote[k] > 0 for k in ("input_limit", "output_limit"))
                or not all(type(quote[k]) is int and quote[k] >= 0 for k in ("input_nusd", "output_nusd"))
            ):
                raise ValueError("Invalid recorded guarded pool member identity")
            seen.add((instance, model))
        return cls(**record)


async def prepare_coding_pool(
    client, receipts, budget_id, name, *, admitted=None, reactive=False, input_policy=None, input_limit=None,
    bind_destinations=False,
):
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.pool_input import require_pool_input_policy

    if getattr(client, "supports_guarded_chat_pools", False) is not True:
        raise UnsettledTurn("contract_changed", "This llmcore build lacks saved guarded pools")
    require_guarded_chat(client, stream=True)
    ledger = BudgetLedger(receipts.journal, receipts.workspace)
    guard = await asyncio.to_thread(ledger.bind, budget_id, receipts.budget_owner)
    try:
        if input_policy is not None:
            require_pool_input_policy(client, input_policy, input_limit=input_limit)
        pool = CodingPool.preview(
            client, name, guard.output_limit, reactive=reactive or input_policy is not None,
            bind_destinations=bind_destinations or bool(admitted and admitted.destination_bindings()),
        )
        if admitted is not None and admitted != pool:
            raise ValueError("The guarded pool membership, destinations, tariffs or routing policy changed")
    except UnsettledTurn:
        raise
    except ValueError as exc:
        raise UnsettledTurn("contract_changed", str(exc)) from exc
    return guard, pool


async def bind_coding_pool(client, receipts):
    guard, pool = await prepare_coding_pool(
        client, receipts, receipts.budget_id, receipts.pool_name,
        admitted=receipts.pool, reactive=receipts.reactive_context,
        input_policy=receipts.opened.get("pool_input_policy"),
        input_limit=receipts.opened.get("pool_input_limit"),
        bind_destinations=receipts.headless_pool_scope,
    )
    if receipts.pool is None:
        await receipts.add("turn.pool_admitted", "", pool=asdict(pool))
    return guard, pool
