"""Fit and describe Lite research prompts before model dispatch."""

from dataclasses import dataclass

from wairu.sessions.context_window import declared_output_token_parameter

RESEARCH_CONTEXT_LIMIT = "research_context_limit"


class ResearchContextLimit(ValueError):
    def __init__(self, input_tokens: int, input_limit: int):
        self.input_tokens = input_tokens
        self.input_limit = input_limit
        super().__init__(
            f"The required research prompt could not fit. Local estimate {input_tokens:,} tokens, "
            f"available input {input_limit:,}. Adjust [wairu.context].max_context_tokens or select a model "
            "with a larger window, then resume this study."
        )

    def checkpoint(self) -> dict[str, int]:
        return {"input_tokens": self.input_tokens, "input_limit": self.input_limit}


@dataclass(frozen=True)
class ResearchPrompt:
    system: str
    query: str
    response_reserve: int
    passages: int
    includes_background: bool


async def fit_research_iteration_prompt(llm, provider, model, *, input_limit, passages, render) -> ResearchPrompt:
    """Fit optional context around the exact system and study instructions."""
    from llmcore.exceptions import RequiredContextOverflow

    reserves = llm.default_context_reserves
    # An explicit positive reserve also tells llmcore to preserve the current
    # query and system messages when it prepares the actual tool request.
    reserve = reserves.reserved_response_tokens or 1

    async def measure(count, include_background):
        system, query = await render(count, include_background)
        candidate = ResearchPrompt(system, query, reserve, count, include_background)
        try:
            preview = await llm.preview_context_for_chat(
                query, system_message=system, provider_name=provider, model_name=model,
                local_only=True, enable_rag=False, response_token_reserve=reserve,
                context_reserves=reserves, include_window_evidence=True,
            )
        except RequiredContextOverflow as exc:
            limit = min(exc.available_input, input_limit or exc.available_input)
            return None, ResearchContextLimit(exc.required_input, limit)
        tokens = preview["final_token_count"]
        remaining = preview["available_context_tokens"]
        limit = min(remaining, input_limit or remaining)
        messages = [(row["role"], row["content"]) for row in preview["prepared_messages"]]
        if tokens > limit or messages != [("system", system), ("user", query)]:
            return None, ResearchContextLimit(tokens, limit)
        return candidate, None

    full, _ = await measure(passages, True)
    if full is not None:
        return full

    best, failure = await measure(0, False)
    if best is None:
        raise failure

    # Prefer the most recent complete passage set. Keep only measured drafts
    # and test the middle of the remaining interval to bound preview work.
    low, high = 1, passages
    while low <= high:
        middle = (low + high) // 2
        candidate, _ = await measure(middle, False)
        if candidate is None:
            high = middle - 1
        else:
            best = candidate
            low = middle + 1
    candidate, _ = await measure(best.passages, True)
    return candidate or best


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
