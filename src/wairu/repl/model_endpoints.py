"""Project OpenRouter endpoint observations for the operator."""

import inspect
from datetime import datetime, timezone
from decimal import Decimal, localcontext

_TOKEN_RATE_LABELS = {
    "prompt": "input", "completion": "output", "input_cache_read": "cache read", "input_cache_write": "cache write",
}


def _amount(rate: Decimal, count: int) -> str:
    with localcontext() as context:
        context.prec = 64  # Enough for the producer's maximum rate precision and token limit.
        return format(rate * count, "f")


async def openrouter_model_endpoints(model: str, endpoint: str | None = None) -> dict:
    from llmcore.exceptions import ProviderError

    try:
        from llmcore.providers.openrouter_endpoint_prices import read_endpoint_prices
    except ImportError:
        raise ValueError("This llmcore build does not expose the public OpenRouter endpoint catalog.") from None

    model = model.removeprefix("openrouter:")
    try:
        scope = {"endpoint": endpoint} if endpoint and "endpoint" in inspect.signature(read_endpoint_prices).parameters else {}
        options = await read_endpoint_prices(model, **scope)
    except ProviderError as exc:
        if exc.status_code == 404:
            raise ValueError("The public OpenRouter catalog has no endpoint listing for this model.") from None
        raise ValueError("Could not verify the public OpenRouter endpoint catalog.") from None
    if endpoint is not None:
        options = tuple(row for row in options if row.tag == endpoint)
        if not options:
            raise ValueError("The endpoint tag is absent from this model's public listing.")
        if len(options) > 1:
            raise ValueError("The endpoint tag matches multiple rows in this model's public listing.")
    return {
        "schema": "wairu.openrouter.endpoints.v1",
        "model": model,
        "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoints": [
            {
                "tag": row.tag, "provider_name": row.provider_name, "context_tokens": row.context_length,
                "max_completion_tokens": row.max_completion_tokens, "supported_parameters": list(row.supported_parameters),
                "pricing": {name: format(value, "f") for name, value in row.pricing},
                "full_window_prompt_usd": _amount(dict(row.pricing)["prompt"], row.context_length),
            }
            for row in sorted(options, key=lambda entry: (entry.tag, entry.provider_name))
        ],
    }


def format_openrouter_model_endpoints(report: dict) -> str:
    endpoints = report["endpoints"]
    lines = [f"OpenRouter public catalog · {report['model']} · {report['observed_at']}"]
    for row in endpoints:
        output = row["max_completion_tokens"]
        limit = f"{output:,}" if output is not None else "unlisted"
        lines.append(f"{row['tag']} · {row['provider_name']} · {row['context_tokens']:,} context · {limit} max output")
        prices = row["pricing"]
        rates = [f"{label} {_amount(Decimal(prices[key]), 1_000_000)}" for key, label in _TOKEN_RATE_LABELS.items()
                 if key in prices]
        lines.append(f"  USD per 1M tokens · {', '.join(rates)} · full window at input rate ${row['full_window_prompt_usd']}")
        extra = [f"{key} {value}" for key, value in prices.items() if key not in _TOKEN_RATE_LABELS]
        if extra:
            lines.append(f"  Other published price fields · {', '.join(extra)}")
        if parameters := row["supported_parameters"]:
            lines.append(f"  Parameters · {', '.join(parameters)}")
    if not endpoints:
        lines.append("No endpoints listed.")
    return "\n".join(lines)
