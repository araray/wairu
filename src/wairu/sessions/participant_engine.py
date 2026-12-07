"""Host-mediated Darwin execution for read-only conversation advice."""

import asyncio

from wairu.sessions.council import _ask
from wairu.sessions.journal import contract_digest


def participant_engine(client, name):
    if name == "lite":
        return None
    if name != "darwin":
        raise ValueError("Choose lite or darwin for a conversation participant.")
    describe = getattr(client, "describe_hosted_advice_engine", None)
    if not callable(describe) or not callable(getattr(client, "run_hosted_advice_engine", None)):
        raise ValueError("The installed llmcore does not support host-governed Darwin advice.")
    return describe(name)


async def ask_darwin(client, member, call, seat, brief, system, guard, options, phase_event):
    from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused, AdviceModelReply

    descriptor = member["engine_descriptor"]
    if participant_engine(client, "darwin") != descriptor:
        return {"status": "engine_changed"}
    limits = member["limits"]
    attempts = []

    async def dispatch(intent):
        phase_system, phase_input = [], []
        for message in intent.messages:
            if message.role == "system":
                phase_system.append(message.content)
            elif message.role == "user":
                phase_input.append(message.content)
            else:
                raise AdviceModelRefused("engine_prompt_unsupported")
        if not phase_input:
            raise AdviceModelRefused("engine_prompt_unsupported")
        prompt = "\n\n".join(phase_input)
        instructions = "\n\n".join([system, *phase_system])
        identity = {"request_id": call["request_id"], "engine": "darwin",
                    "phase": intent.operation, "attempt": len(attempts) + 1,
                    "input_sha256": contract_digest({"prompt": prompt, "system": instructions})}
        await asyncio.to_thread(phase_event, "started", identity)
        reply = await _ask(
            client, seat, prompt, instructions,
            limits["timeout_seconds"], guard, **options,
        )
        receipt = {**identity, "status": reply["status"], "resolved": reply.get("resolved"), "usage": reply.get("usage")}
        await asyncio.to_thread(phase_event, "returned", receipt)
        attempts.append(receipt)
        if reply["status"] != "returned":
            raise AdviceModelRefused(reply["status"])
        usage = receipt["usage"] or {}
        return AdviceModelReply(reply["response"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    try:
        async with asyncio.timeout(limits["timeout_seconds"]):
            result = await client.run_hosted_advice_engine(
                "darwin", descriptor=descriptor, question=call["question"],
                context=brief if brief != call["question"] else "",
                provider=seat.instance or seat.provider, model=seat.model,
                max_iterations=limits["darwin_max_iterations"],
                max_model_attempts=limits["darwin_max_model_attempts"],
                planning_mode=limits["darwin_planning_mode"], request_model=dispatch,
            )
        status, response = result.status, result.response
    except TimeoutError:
        status, response = "timed_out", ""

    accounted = [row["usage"] for row in attempts if row["usage"] is not None]
    usage = None
    if accounted:
        sources = {row.get("token_source", "unknown") for row in accounted}
        usage = {key: sum(row.get(key, 0) for row in accounted)
                 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        usage["token_source"] = sources.pop() if len(sources) == 1 else "mixed"
    return {"status": status, "response": response, "usage": usage,
            "resolved": next((row["resolved"] for row in reversed(attempts) if row["resolved"]), None)}
