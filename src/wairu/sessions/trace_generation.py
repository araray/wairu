"""Inspect OpenRouter accounting for a generation identified in a private trace."""

import asyncio
import codecs
import time
import zlib
from datetime import datetime, timezone
from types import SimpleNamespace

from wairu.sessions.trace_bodies import _load_http_body
from wairu.sessions.trace_wire_diff import _selector
from wairu.sessions.trace_wire_response import (
    _MAX_DECODED,
    _MAX_FRAMES,
    _inflate,
    _is_sse,
    _json,
    _sse_events,
)

GENERATION_USAGE = "Use trace generation FILE ATTEMPT.EXCHANGE [INSTANCE]."


def _generation_from_body(receipt, data):
    try:
        from llmcore.providers.openrouter_generation import generation_identifier
    except ImportError:
        return "unsupported_llmcore", None

    prefix = receipt["state"] == "prefix"
    encoding = receipt.get("content_encoding", "identity")
    if encoding not in ("identity", "gzip", "deflate"):
        return "unsupported_encoding", None
    try:
        decoded = _inflate(data, encoding)
        if len(decoded) > _MAX_DECODED:
            return "observation_limit", None
        text = codecs.getincrementaldecoder("utf-8-sig")().decode(decoded, final=not prefix)
        streamed = _is_sse(text)
        if prefix and not streamed:
            return "generation_unobserved", None
        events = _sse_events(text, {"comments": 0}) if streamed else ((text, 0),)
        expected_object = "chat.completion.chunk" if streamed else "chat.completion"
        generation = None
        for count, (value, end) in enumerate(events, 1):
            if end is None or (streamed and value == "[DONE]"):
                break
            if count > _MAX_FRAMES:
                return "observation_limit", None
            frame = _json(value)
            if not isinstance(frame, dict):
                return "unreadable_response", None
            if frame.get("object") != expected_object or not isinstance(frame.get("choices"), list):
                continue
            if frame.get("id") is None:
                continue
            identifier = generation_identifier(frame["id"])
            if generation is not None and identifier != generation:
                return "ambiguous_generation", None
            generation = identifier
    except (OSError, EOFError, ValueError, RecursionError, zlib.error):
        return "unreadable_response", None
    return ("generation_observed", generation) if generation is not None else ("generation_unobserved", None)


def _read_generation(path, selector):
    attempt, exchange = _selector(selector, GENERATION_USAGE)
    receipt, body = _load_http_body(path, attempt, exchange, "response", require_transport=True, include_route=True)
    report = {"schema": "wairu.trace.generation.v1", **{
        key: receipt[key] for key in ("attempt", "exchange", "provider", "instance", "route_outcome", "expires_at")
    }, "body_state": receipt["state"]}
    if receipt["provider"] != "openrouter":
        return {**report, "state": "unsupported_provider"}, None
    if body is None or receipt["state"] == "unavailable":
        return {**report, "state": receipt["state"]}, None
    if receipt.get("endpoint") != "chat_completions" or receipt.get("status_code") != 200:
        return {**report, "state": "generation_unobserved"}, None
    state, identifier = _generation_from_body(receipt, body)
    if time.time() >= receipt["expires_at"]:
        return {**report, "state": "expired"}, None
    return {**report, "state": state}, identifier


def inspect_generation(path, selector):
    return _read_generation(path, selector)[0]


async def lookup_generation(path, selector, instance, *, config_path=None):
    """Read a provider charge without dispatching inference or settling a host receipt."""
    from llmcore.providers.openrouter_provider import OPENROUTER_BASE_URL, OpenRouterProvider

    from wairu.credentials import (
        CredentialError,
        _load_provider_config,
        _provider_entries,
        open_provider_instance,
        provider_instance_name,
    )

    report, identifier = await asyncio.to_thread(_read_generation, path, selector)
    if identifier is None:
        return report
    name = provider_instance_name(instance)
    if name is None or name != report["instance"]:
        raise ValueError("Select the OpenRouter instance recorded in this capture.")
    try:
        config = await asyncio.to_thread(_load_provider_config, SimpleNamespace(config_path=config_path), load_dotenv_file=False)
    except CredentialError as exc:
        raise ValueError(str(exc)) from None
    settings = _provider_entries(config).get(name)
    if settings is None or settings["type"] != "openrouter":
        raise ValueError("The recorded instance must be configured as OpenRouter in the selected profile.")
    base = settings.get("base_url") or OPENROUTER_BASE_URL
    if not isinstance(base, str) or base.rstrip("/") != OPENROUTER_BASE_URL:
        raise ValueError("Generation usage lookups require the official OpenRouter API root.")
    try:
        async with open_provider_instance(name, settings) as provider:
            if not isinstance(provider, OpenRouterProvider):
                raise ValueError("The selected adapter is unavailable.")
            if provider._direct_base_url() != OPENROUTER_BASE_URL:
                raise ValueError("The resolved origin differs from OpenRouter.")
            operation = getattr(provider, "get_generation_usage", None)
            if not callable(operation):
                return {**report, "state": "unsupported_llmcore"}
            if time.time() >= report["expires_at"]:
                return {**report, "state": "expired"}
            evidence = await operation(identifier)
    except TimeoutError:
        raise ValueError("OpenRouter generation lookup timed out.") from None
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:
            return {**report, "state": "generation_unavailable"}
        if getattr(exc, "status_code", None) in (401, 403):
            raise ValueError("OpenRouter rejected the generation lookup. Check the selected credential.") from None
        raise ValueError("Could not read the generation. Check the selected OpenRouter instance and credential.") from None
    if evidence.generation_id != identifier:
        raise ValueError("OpenRouter did not confirm the captured generation.")
    return {**report, "state": "reported", "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "usage": {
        "model": evidence.model, "serving_provider": evidence.provider_name,
        "fee_usd": format(evidence.total_cost_usd, "f"), "native_input_tokens": evidence.native_prompt_tokens,
        "native_output_tokens": evidence.native_completion_tokens, "byok": evidence.is_byok,
        "cancelled": evidence.cancelled,
    }}


def format_generation(report):
    lines = [f"OpenRouter generation · exchange {report['attempt']}.{report['exchange']} · "
             f"{report['state'].replace('_', ' ')}", f"Local provider attempt · {report['route_outcome']}"]
    if usage := report.get("usage"):
        lines.append(f"Provider-reported fee · ${usage['fee_usd']} USD · {usage['model']}")
        if provider := usage["serving_provider"]:
            lines.append(f"Serving provider · {provider}")
        parts = [f"{usage[key]:,} {label}" for key, label in (
            ("native_input_tokens", "input"), ("native_output_tokens", "output"),
        ) if usage[key] is not None]
        if parts:
            lines.append("Native tokens · " + " · ".join(parts))
        if usage["cancelled"]:
            lines.append("Provider marked this generation cancelled.")
        if usage["byok"]:
            lines.append("Provider reported bring-your-own-key billing.")
    elif report["state"] == "generation_observed":
        if instance := report["instance"]:
            lines.append(f"Add {instance} after the exchange selector in the shell to query its usage.")
    return "\n".join(lines)
