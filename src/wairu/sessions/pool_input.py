"""Durable no-send evidence at the native input boundary of a guarded pool."""

from wairu.sessions.spending import BudgetLedger


def local_input_proof(record, cap):
    from llmcore.context.recovery import LocalInputLimitRejection

    proof = LocalInputLimitRejection(**record)
    if not cap or proof.input_limit != min(cap, max(0, proof.context_window - proof.reserved_tokens)):
        raise ValueError("Native input rejection differs from its admitted limit")
    return proof


def pool_input_recovery(turn, attempt, refusals, cap):
    from llmcore.context.recovery import GuardedPoolInputRecovery
    from llmcore.sessions.completion import pooled_spend_attempt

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
    return GuardedPoolInputRecovery(record, previous)
