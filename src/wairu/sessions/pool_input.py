"""Durable no-send evidence from guarded pool input checks."""

from wairu.sessions.journal import contract_digest

CAPPED_CODING_POOL_TURN_VERSION = 53


def coding_opening_version(opening):
    version = opening.get("version")
    if version == CAPPED_CODING_POOL_TURN_VERSION:
        return opening.get("coding_pool_profile_version")
    return version


def coding_pool_input_limit(protocol):
    cap = protocol.get("coding_pool_input_limit", 0)
    if type(cap) is not int or cap < 0:
        raise ValueError("wairu.protocol.coding_pool_input_limit must be a nonnegative integer")
    return cap


def require_pool_input_policy(client, expected=None):
    from wairu.sessions.coding_receipts import UnsettledTurn

    routing = getattr(client, "routing", None)
    settings = routing.settings() if routing is not None else {}
    if (getattr(client, "supports_guarded_pool_input_recovery", False) is not True
            or not settings.get("reroute_on_context_overflow")):
        raise UnsettledTurn("contract_changed", "A capped pool requires native context fallback")
    policy = contract_digest(settings)
    if expected is not None and policy != expected:
        raise UnsettledTurn("contract_changed", "The recorded pool routing policy changed")
    return policy


def local_input_proof(record, cap):
    from llmcore.context.recovery import LocalInputLimitRejection

    if cap and "preparation_source" in record:
        from llmcore.context.recovery import PreparationInputRejection

        return PreparationInputRejection(**record)
    proof = LocalInputLimitRejection(**record)
    if not cap or proof.input_limit != min(cap, max(0, proof.context_window - proof.reserved_tokens)):
        raise ValueError("Native input rejection differs from its admitted limit")
    return proof


def input_refusal_status(refusal):
    proof = refusal["rejection"]
    fields = ("instance", "model", "input_tokens", "input_limit", "preparation_source")
    return {"step": refusal["step"], "at": refusal["sequence"], **{key: proof[key] for key in fields if key in proof}}


def pool_input_recovery(turn, attempt, refusals, cap, *, client):
    from llmcore.context.recovery import GuardedPoolInputRecovery
    from llmcore.sessions.completion import pooled_spend_attempt

    from wairu.sessions.spending import BudgetLedger

    pool = turn.pool
    ledger = BudgetLedger(turn.journal, turn.workspace)
    key = attempt["completion"]["key"]

    async def record(proof):
        charge = pooled_spend_attempt(key, pool.name, proof.instance, proof.model)

        def verify_no_admission(db):
            if ledger.has_admission(db, turn.budget_id, [charge]):
                raise ValueError("A refused pool member already has a spending admission")

        await turn.add(
            "attempt.pool_input_refused", f"{attempt['sequence']}-{len(refusals) + 1}",
            step=attempt["step"], attempt_sequence=attempt["sequence"], rejection=proof.record(),
            before_insert=verify_no_admission,
        )

    previous = tuple(local_input_proof(row["rejection"], cap) for row in refusals.values())
    if getattr(client, "supports_guarded_pool_preparation_recovery", False) is True:
        return GuardedPoolInputRecovery(record, previous, include_preparation=True)
    return GuardedPoolInputRecovery(record, previous)
