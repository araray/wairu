"""Durable no-send evidence from guarded pool input checks."""

from wairu.sessions.journal import contract_digest

CAPPED_CODING_POOL_TURN_VERSION = 53
DIRECT_INPUT_WINDOW_TURN_VERSION = 54
MODEL_WINDOW_INPUT_LIMIT = "model-window"


def coding_opening_version(opening):
    version = opening.get("version")
    if version == CAPPED_CODING_POOL_TURN_VERSION:
        return opening.get("coding_pool_profile_version")
    if version == DIRECT_INPUT_WINDOW_TURN_VERSION:
        return opening.get("direct_input_window_profile_version")
    return version


def valid_pool_input_limit(limit):
    return (type(limit) is int and limit > 0) or limit == MODEL_WINDOW_INPUT_LIMIT


def configured_pool_input_limit(protocol, key="coding_pool_input_limit"):
    limit = protocol.get(key, 0)
    if not (type(limit) is int and limit == 0) and not valid_pool_input_limit(limit):
        raise ValueError(f'wairu.protocol.{key} must be a nonnegative integer or "{MODEL_WINDOW_INPUT_LIMIT}"')
    return limit


def native_input_limit_options(limit):
    if limit == MODEL_WINDOW_INPUT_LIMIT:
        return {"enforce_input_window": True}
    return {"max_input_tokens": limit} if limit else {}


def require_pool_input_policy(client, expected=None, *, input_limit=None):
    from wairu.sessions.coding_receipts import UnsettledTurn

    routing = getattr(client, "routing", None)
    settings = routing.settings() if routing is not None else {}
    if (getattr(client, "supports_guarded_pool_input_recovery", False) is not True
            or not settings.get("reroute_on_context_overflow")):
        raise UnsettledTurn("contract_changed", "A pool input limit requires native context fallback")
    if (input_limit == MODEL_WINDOW_INPUT_LIMIT
            and getattr(client, "supports_guarded_pool_window_recovery", False) is not True):
        raise UnsettledTurn("contract_changed", "This llmcore build cannot enforce each pool member's input window")
    policy = contract_digest(settings)
    if expected is not None and policy != expected:
        raise UnsettledTurn("contract_changed", "The recorded pool routing policy changed")
    return policy


def local_input_proof(record, cap):
    from llmcore.context.recovery import LocalInputLimitRejection

    if not valid_pool_input_limit(cap):
        raise ValueError("A pool input refusal requires a recorded input limit")
    if "preparation_source" in record:
        from llmcore.context.recovery import PreparationInputRejection

        return PreparationInputRejection(**record)
    proof = LocalInputLimitRejection(**record)
    available = max(0, proof.context_window - proof.reserved_tokens)
    expected = available if cap == MODEL_WINDOW_INPUT_LIMIT else min(cap, available)
    if proof.input_limit != expected:
        raise ValueError("Native input rejection differs from its admitted limit")
    return proof


def input_refusal_status(refusal):
    from wairu.sessions.context_retry_evidence import counted_context_input

    proof = refusal["rejection"]
    fields = ("instance", "model", "input_tokens", "input_limit", "preparation_source")
    status = {"step": refusal["step"], "at": refusal["sequence"], **{key: proof[key] for key in fields if key in proof}}
    if count := counted_context_input(proof):
        status["counted_input_tokens"] = count
    return status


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
