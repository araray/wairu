"""Preflight the intact, tool-free Lite research planning request."""

from wairu.sessions.context_window import declared_output_token_parameter


async def prepare_research_planning_context(llm, provider, instance, model, messages, input_limit):
    from llmcore.exceptions import ContextLengthError, RequiredContextOverflow

    system, user = messages
    if (system.role, user.role) != ("system", "user"):
        raise ValueError("Research planning requires a system message and a user message.")
    reserves = llm.default_context_reserves
    evidence = {
        "decision": "model_window",
        "input_tokens": 0,
        "model_window": 0,
        "wairu_input_limit": input_limit,
        "output_tokens": 0,
        "safety_margin_tokens": reserves.safety_margin_tokens,
        "window_source": "unavailable",
    }
    try:
        preview = await llm.preview_context_for_chat(
            user.content, system_message=system.content, provider_name=instance, model_name=model,
            local_only=True, enable_rag=False, response_token_reserve=1, context_reserves=reserves,
            include_window_evidence=True,
        )
    except ContextLengthError as error:
        required = error.required_input if isinstance(error, RequiredContextOverflow) else error.actual
        evidence.update(input_tokens=required, model_window=error.limit)
        if error.context_window_evidence is not None:
            evidence["window_source"] = error.context_window_evidence.source
        return evidence, {}

    count = preview["final_token_count"]
    window = preview["max_tokens_for_model"]
    selection = preview.get("context_window_evidence", {})
    evidence.update(input_tokens=count, model_window=window, window_source=selection.get("source", "unavailable"))
    prepared = [(row["role"], row["content"]) for row in preview["prepared_messages"]]
    if prepared != [(message.role, message.content) for message in messages]:
        evidence["decision"] = "changed_input"
        return evidence, {}
    if input_limit and count > input_limit:
        evidence["decision"] = "input_cap"
        return evidence, {}

    remaining = window - count - reserves.safety_margin_tokens
    if remaining < 1:
        return evidence, {}
    parameter = declared_output_token_parameter(provider, model)
    if parameter is None:
        evidence["decision"] = "output_cap_unavailable"
        return evidence, {}

    output = min(remaining, reserves.reserved_response_tokens or remaining)
    card = llm.get_model_card(provider.get_name(), model)
    model_output = getattr(getattr(card, "context", None), "max_output_tokens", None)
    if type(model_output) is int and model_output > 0:
        output = min(output, model_output)
    evidence.update(decision="admitted", output_tokens=output)
    return evidence, {parameter: output}
