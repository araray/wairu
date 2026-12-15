"""Host-mediated Darwin execution for isolated coordination advice."""

import asyncio
import inspect

from wairu.sessions.journal import contract_digest


class AdviceReplayConflict(ValueError):
    """The host cannot match a saved phase to the current request."""


def participant_engine(client, name, *, replayable=False, reflect_initial_context=None):
    if name == "lite":
        return None
    if name != "darwin":
        raise ValueError("Choose lite or darwin for a conversation participant.")
    describe = getattr(client, "describe_hosted_advice_engine", None)
    if not callable(describe) or not callable(getattr(client, "run_hosted_advice_engine", None)):
        raise ValueError("The installed llmcore does not support host-governed Darwin advice.")
    from wairu.sessions.darwin_stream import reflection_context_enabled

    parameters = inspect.signature(describe).parameters
    if reflect_initial_context is None:
        config = getattr(client, "config", {}) or {}
        settings = config.get("wairu", {}).get("darwin", {})
    else:
        settings = {"reflect_initial_context": reflect_initial_context}
    options = {}
    if reflection_context_enabled(settings, supported="reflect_initial_context" in parameters):
        options["reflect_initial_context"] = True
    if replayable:
        if "replayable" not in parameters:
            raise ValueError("Install an llmcore build with replayable Darwin advice.")
        options["replayable"] = True
    return describe(name, **options)


async def run_darwin_advice(client, descriptor, question, seat, brief, system, limits, request, phase_event):
    from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused, AdviceModelReply

    try:
        admitted = participant_engine(
            client, "darwin", replayable=descriptor.get("recovery") == "phase_prefix",
            reflect_initial_context=descriptor.get("reflect_initial_context", False),
        )
    except ValueError:
        return "engine_changed", ""
    if admitted != descriptor:
        return "engine_changed", ""
    attempts = 0

    async def dispatch(intent):
        nonlocal attempts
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
        attempts += 1
        identity = {"engine": "darwin", "phase": intent.operation, "model_call": attempts,
                    "input_sha256": contract_digest({"prompt": prompt, "system": instructions})}
        started = await phase_event("started", identity)
        if started is False:
            raise AdviceModelRefused("paused")
        reply = await request(prompt, instructions, started)
        receipt = {**identity, "status": reply["status"], "resolved": reply.get("resolved"), "usage": reply.get("usage")}
        await phase_event("returned", receipt)
        if reply["status"] != "returned":
            raise AdviceModelRefused(reply["status"])
        usage = receipt["usage"] or {}
        return AdviceModelReply(reply["response"], usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0)

    conflict = None

    async def guarded_dispatch(intent):
        nonlocal conflict
        try:
            return await dispatch(intent)
        except AdviceReplayConflict as exc:
            conflict = exc
            raise AdviceModelRefused("replay_conflict") from exc

    result = await client.run_hosted_advice_engine(
        "darwin", descriptor=descriptor, question=question, context=brief if brief != question else "",
        provider=seat.instance or seat.provider, model=seat.model,
        max_iterations=limits["darwin_max_iterations"], max_model_attempts=limits["darwin_max_model_attempts"],
        planning_mode=limits["darwin_planning_mode"], request_model=guarded_dispatch,
    )
    if conflict is not None:
        raise conflict
    return result.status, result.response


async def ask_darwin(client, member, call, seat, brief, system, guard, options, phase_event):
    from wairu.sessions.council import _ask

    limits = member["limits"]
    attempts = []

    async def event(kind, identity):
        identity = dict(identity)
        identity["attempt"] = identity.pop("model_call")
        identity["request_id"] = call["request_id"]
        await asyncio.to_thread(phase_event, kind, identity)
        if kind == "returned":
            attempts.append(identity)

    async def request(prompt, instructions, _started):
        return await _ask(client, seat, prompt, instructions, limits["timeout_seconds"], guard, **options)

    try:
        async with asyncio.timeout(limits["timeout_seconds"]):
            status, response = await run_darwin_advice(
                client, member["engine_descriptor"], call["question"], seat, brief, system, limits, request, event,
            )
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
