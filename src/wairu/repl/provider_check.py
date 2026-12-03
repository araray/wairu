"""Explicit catalog and inference diagnostics for one configured provider instance."""

import asyncio
import json
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import partial
from inspect import signature
from secrets import token_hex
from time import monotonic

from wairu.credentials import (
    NEEDS_PROVIDER_KEY, CredentialError, _load_provider_config, _origin, _provider_entries,
    provider_instance_name, provider_inventory,
)
from wairu.repl.model_catalog import (
    EFFORTS, MODEL_ID, _LIVE_ADAPTERS, _fetch, listing_failure, native_openrouter_catalog_settings,
)
from wairu.repl.route_picker import (
    instance_effort_choices, provider_effort_options, split_model_reference, worker_effort_choices,
)
from wairu.sessions.usage import UsageRoute, UsageTally, estimate_route_cost

_USAGE = "Use /provider check [INSTANCE[:MODEL]] [--chat | --tools] [--effort LEVEL] [--profile]."
_CHAT_TIMEOUT = 20
_CHAT_MAX_TOKENS = 64
_TOOLS_MAX_TOKENS = 256
_PROBE_TOOL = "wairu_probe"
_PROBE_EFFORTS = ("default", *EFFORTS)
_OUTPUT_CAPS = ("max_tokens", "max_completion_tokens", "max_output_tokens", "num_predict", "max_new_tokens")
_CHECK_LABELS = {
    "responded": "Model catalog answered",
    "missing_credentials": "API key needed. Check /auth",
    "unsupported": "Live catalog check unavailable for this adapter",
    "authentication_rejected": "Authentication rejected. Check the credential shown below and /auth",
    "access_denied": "Access denied. Check account permissions and the configured endpoint",
    "listing_unavailable": "The configured endpoint has no model listing",
    "rate_limited": "The provider rate-limited model listing",
    "provider_error": "The provider returned a service error",
    "request_rejected": "The provider rejected model listing",
    "timed_out": "Model listing timed out",
    "connection_failed": "Could not connect to the configured endpoint",
    "failed": "Could not read the model listing. Check the provider configuration and key source",
}
_CHAT_LABELS = {
    "responded": "Chat endpoint answered",
    "unsupported": "A bounded chat probe is unavailable for this route",
    "missing_model": "Choose an exact chat model with INSTANCE:MODEL",
    "route_not_found": "The chat endpoint or model was not found",
    "unsupported_effort": "The selected model does not offer that reasoning effort",
    "effort_catalog_unavailable": "Could not verify reasoning effort in the OpenRouter catalog",
    "rate_limited": "The provider rate-limited the chat probe",
    "provider_error": "The chat endpoint returned a service error",
    "request_rejected": "The provider rejected the chat request",
    "timed_out": "The chat probe timed out",
    "failed": "Could not run the chat probe. Check the provider configuration and key source",
    "interrupted": "Probe interrupted",
}
_TOOL_LABELS = {
    "responded": "Native tool round trip verified",
    "unsupported": "A bounded tool probe is unavailable for this route",
    "missing_tool_call": "Model returned no native tool call",
    "invalid_tool_call": "Model returned a tool call that did not match the probe",
    "output_limit": "The model reached the probe's output limit",
    "feedback_not_followed": "The model did not return the value from the native tool result",
}


def _target(session, providers, reference, *, use_profile_default):
    if reference is None:
        if getattr(getattr(session, "_router", None), "enabled", False):
            raise ValueError("Choose an exact instance with /provider check INSTANCE[:MODEL] when routing is automatic.")
        info = session.get_session_info()
        name, model = provider_instance_name(info.get("provider")), info.get("model")
        if name in (None, "pool", "default"):
            raise ValueError(_USAGE)
        if model == "default" or use_profile_default:
            model = None
    else:
        name, _, model = split_model_reference(reference, providers)
        if name is None:
            name, model = provider_instance_name(reference), None
        elif not model:
            raise ValueError(_USAGE)
    if name not in providers:
        raise ValueError("Unknown configured provider instance. See /status providers.")
    if model is None:
        model = providers[name].get("default_model")
    if model is not None and (not isinstance(model, str) or len(model) > 256 or not model.isprintable()
                              or not MODEL_ID.fullmatch(model) or "://" in model):
        raise ValueError("Use a valid model ID. " + _USAGE)
    return name, model


def _top_choice(response):
    if isinstance(response, Mapping) and isinstance(choices := response.get("choices"), list):
        if choices and isinstance(choices[0], Mapping):
            return choices[0]
    return {}


def _usage_counts(response):
    if isinstance(response, Mapping) and isinstance(usage := response.get("usage"), Mapping):
        return {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                if type(usage.get(key)) is int and 0 <= usage[key] <= 2**31 - 1}
    return {}


class ProviderProbeUsage:
    """Process-local metering for explicit diagnostics, independent of chat turns."""

    def __init__(self):
        self.tally = UsageTally()
        self.samples = Counter()
        self.reported_totals = Counter()
        self.outcomes = Counter()
        self.latest = {}

    async def request(self, instance, route, client, messages, **options):
        try:
            response = await instance.chat_completion(messages, **options)
        except asyncio.CancelledError:
            self.outcomes["interrupted"] += 1
            self.tally.record_unmetered(route=route)
            raise
        except Exception:
            self.outcomes["failed"] += 1
            self.tally.record_unmetered(route=route)
            raise
        self.outcomes["returned"] += 1
        counts = _usage_counts(response)
        for key in counts:
            self.samples[None, key] += 1
            self.samples[route, key] += 1
        if "total_tokens" in counts:
            self.reported_totals[None] += counts["total_tokens"]
            self.reported_totals[route] += counts["total_tokens"]
        if counts.keys() & {"prompt_tokens", "completion_tokens"}:
            prompt, completion = counts.get("prompt_tokens", 0), counts.get("completion_tokens", 0)
            complete = {"prompt_tokens", "completion_tokens"} <= counts.keys()
            cost = estimate_route_cost(client, route, prompt, completion) if complete else None
            self.tally.record_call(prompt, completion, cost_usd=cost, route=route, complete=complete)
        else:
            self.tally.record_unmetered(route=route)
        return response

    def remember(self, report):
        instance = report["instance"]
        self.latest.pop(instance, None)
        self.latest[instance] = {key: report[key] for key in
                                 ("instance", "model", "requested_effort", "status", "check", "http_status")
                                 if key in report}


def _chat_failure(exc):
    status, http_status = listing_failure(exc)
    return {"status": "route_not_found" if status == "listing_unavailable" else status,
            **({"http_status": http_status} if http_status is not None else {})}


async def _tool_roundtrip(instance, model, options, send):
    from llmcore.models import Message, Tool

    from wairu.sessions.tool_dispatch import extract_tool_calls

    tool = Tool(
        name=_PROBE_TOOL,
        description="Return a short verification code for this diagnostic.",
        parameters={"type": "object", "properties": {"operation": {"type": "string", "enum": ["ping"]}},
                    "required": ["operation"], "additionalProperties": False},
    )
    messages = [Message(role="user", content=(
        f"Call {_PROBE_TOOL} once with operation ping. After receiving the tool result, "
        "reply with only the value of code from that result, with no punctuation or formatting."
    ))]
    request = {"model": model, "stream": False, "tools": [tool], **options}
    first = await send(messages, **request)
    report = {"model": model, "stage": "tool_call", "rounds": [{"stage": "tool_call", "usage": _usage_counts(first)}]}
    if _top_choice(first).get("finish_reason") == "length":
        return {**report, "status": "output_limit"}
    try:
        calls = extract_tool_calls(first, strict=True)
    except ValueError:
        return {**report, "status": "invalid_tool_call"}
    if not calls:
        return {**report, "status": "missing_tool_call"}
    if len(calls) != 1 or calls[0]["name"] != _PROBE_TOOL or calls[0]["arguments"] != {"operation": "ping"}:
        return {**report, "status": "invalid_tool_call"}
    call = calls[0]
    # Round-trip the verified proposal and opaque continuation data through the
    # adapter. The only tool result is generated in memory by this diagnostic.
    code = token_hex(4)
    messages += [
        Message(
            role="assistant", content=instance.extract_response_content(first) or "",
            tool_calls=[{"id": call["id"], "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["arguments"]),
            }}],
            metadata=instance.assistant_replay_metadata(first),
        ),
        Message(role="tool", tool_call_id=call["id"], content=json.dumps({"code": code})),
    ]
    report.update(stage="tool_feedback", inference="tool_call_received")
    try:
        second = await send(messages, **request)
    except Exception as exc:
        return {**report, **_chat_failure(exc)}
    report["rounds"].append({"stage": "tool_feedback", "usage": _usage_counts(second)})
    if _top_choice(second).get("finish_reason") == "length":
        return {**report, "status": "output_limit"}
    try:
        repeated = extract_tool_calls(second, strict=True)
    except ValueError:
        return {**report, "status": "invalid_tool_call"}
    if repeated or (instance.extract_response_content(second) or "").strip() != code:
        return {**report, "status": "feedback_not_followed"}
    return {**report, "status": "responded", "inference": "tool_feedback_verified"}


async def _chat_probe(name, model, settings, session_keys, effort, *, tools=False, meter, client):
    from llmcore.models import Message

    from wairu.credentials import open_provider_instance, require_compatible_provider_key

    # Disable transport retries where the adapter exposes this setting. The
    # pinned instance uses its ordinary protocol and model parameter handling.
    settings = {**settings, "max_retries": 0}
    if effort is not None or tools:
        settings["param_policy"] = "strict"
    async with asyncio.timeout(_CHAT_TIMEOUT):
        async with open_provider_instance(name, settings, session_keys=session_keys) as instance:
            require_compatible_provider_key(instance)
            effective = model or instance.default_model
            if not effective:
                return {"status": "missing_model"}
            parameters = instance.get_supported_parameters(effective)
            limit = next((key for key in _OUTPUT_CAPS if key in parameters), None)
            if limit is None:
                return {"status": "unsupported"}
            options = {limit: _TOOLS_MAX_TOKENS if tools else _CHAT_MAX_TOKENS}
            if "disable_sdk_retries" in signature(instance.chat_completion).parameters:
                options["disable_sdk_retries"] = True
            if effort is not None:
                from llmcore.model_cards import get_model_card_registry

                advertised = None
                registry = get_model_card_registry()
                levels = instance_effort_choices(instance, effective, read_card=lambda: (
                    registry.get(name, effective) or registry.get(settings["type"], effective)
                ))
                if (catalog := native_openrouter_catalog_settings(instance)) is not None:
                    try:
                        models, _ = await _fetch(name, catalog, session_keys=session_keys)
                    except Exception as exc:
                        status, http_status = listing_failure(exc)
                        return {"status": "effort_catalog_unavailable", "catalog_status": status,
                                **({"http_status": http_status} if http_status is not None else {})}
                    if (advertised := models.get(effective)) is not None:
                        levels = instance_effort_choices(instance, effective, advertised=advertised)
                if effort not in levels:
                    return {"status": "unsupported_effort", "available_efforts": list(levels), "model": effective}
                options.update(provider_effort_options(instance, effective, effort, listed_effort=advertised is not None))
            route = UsageRoute.observed(settings["type"], effective, name)
            send = partial(meter.request, instance, route, client)
            if tools:
                return await _tool_roundtrip(instance, effective, options, send)
            response = await send(
                [Message(role="user", content="Reply with OK.")], model=effective, stream=False, tools=None,
                **options,
            )
    usage = _usage_counts(response)
    if not (top := _top_choice(response)):
        return {"status": "failed", **({"usage": usage} if usage else {})}
    message = top.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    has_text = isinstance(content, str) and bool(content.strip())
    result = {"status": "responded", "inference": "text_received" if has_text else "no_text",
              **({"model": effective} if model is None else {})}
    if isinstance(response.get("usage"), Mapping):
        result["usage"] = usage
    return result


def allows_metered_probe(session):
    return not (getattr(session, "_recorded_budget", None) or getattr(session, "recorded_pool_name", None))


async def check_provider(session, reference=None, *, chat=False, tools=False, profile=False, effort=None,
                         draft_client=None) -> dict:
    """Probe the effective provider with an isolated adapter and keep the result local."""
    if chat and tools:
        raise ValueError("Choose either the chat probe or the native tool probe.")
    inference = chat or tools
    if effort is not None and (not inference or effort not in _PROBE_EFFORTS):
        raise ValueError(f"Use --effort with a chat or tool probe. Choose one of {', '.join(_PROBE_EFFORTS)}.")
    if inference and not allows_metered_probe(session):
        raise ValueError("This conversation uses a spending budget or model pool. Use its regular chat for a metered test.")
    active = getattr(session, "_llmcore", None)
    client = active if draft_client is None else draft_client
    use_profile = profile or client is None
    try:
        config = await asyncio.to_thread(_load_provider_config, session) if use_profile else client.config
    except Exception:
        raise ValueError("Could not read the effective provider configuration.") from None
    providers = _provider_entries(config)
    name, model = _target(session, providers, reference, use_profile_default=profile)
    settings = providers[name]
    inventory = await asyncio.to_thread(provider_inventory, session, instance=name, config=config)
    provider = inventory[name]
    report = {"schema": "wairu.provider.check.v1", "instance": name, "adapter": provider["adapter"],
              "configuration_source": "profile" if use_profile else "loaded" if client is active else "picker",
              "credential_source": provider["credential"], "model": model, "model_listing": "untested",
              "inference": "untested"}
    if url := settings.get("base_url"):
        try:
            report["configured_origin"] = _origin(url)
        except CredentialError:
            pass
    if changes := provider.get("pending_gateway_settings"):
        report["pending_gateway_settings"] = changes
    if inference:
        report["check"] = "tools" if tools else "chat"
        if effort is not None:
            report["requested_effort"] = effort
    if (not inference and provider["adapter"] not in _LIVE_ADAPTERS) or provider["adapter"] is None:
        return {**report, "status": "unsupported"}
    if provider["credential"] in NEEDS_PROVIDER_KEY:
        return {**report, "status": "missing_credentials"}

    started = monotonic()
    meter = None
    if inference:
        meter = getattr(session, "_provider_probe_usage", None)
        if meter is None:
            meter = session._provider_probe_usage = ProviderProbeUsage()
    try:
        keys = getattr(session, "_session_provider_keys", None)
        if inference:
            outcome = await _chat_probe(name, model, settings, keys, None if effort == "default" else effort,
                                        tools=tools, meter=meter, client=client)
        else:
            # A refresh can update an active adapter. A probe uses an isolated instance.
            models, _ = await _fetch(name, settings, session_keys=keys)
            listing = "listed" if model in models else "not_listed" if model is not None else "no_model_selected"
            outcome = {"status": "responded", "model_listing": listing, "listed_text_models": len(models)}
    except asyncio.CancelledError:
        if meter is not None:
            meter.remember({**report, "status": "interrupted"})
        raise
    except Exception as exc:
        if inference:
            outcome = _chat_failure(exc)
        else:
            status, http_status = listing_failure(exc)
            outcome = {"status": status, **({"http_status": http_status} if http_status is not None else {})}
    completed = {**report, **outcome, "elapsed_ms": round((monotonic() - started) * 1000),
                 "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if meter is not None:
        meter.remember(completed)
    return completed


def probe_effort_choices(session, configured, reference, *, profile):
    """Suggest only effort supported by the loaded route or its adapter default."""
    try:
        name, model = _target(session, configured, reference, use_profile_default=profile)
    except ValueError:
        return ()
    if profile or not model:
        return ("default",)
    return tuple(level for level in worker_effort_choices(session, name, model) if level in _PROBE_EFFORTS)


def parse_provider_check(fields):
    flags = {"--chat", "--tools", "--profile"}
    if any(fields.count(flag) > 1 for flag in (*flags, "--effort")):
        raise ValueError(_USAGE)
    effort = None
    options = list(fields)
    if "--effort" in options:
        index = options.index("--effort")
        if index + 1 == len(options) or options[index + 1].startswith("--"):
            raise ValueError(_USAGE)
        effort = options[index + 1]
        del options[index:index + 2]
    route = [field for field in options if field not in flags]
    if len(route) > 1 or any(field.startswith("--") for field in route):
        raise ValueError(_USAGE)
    return route[0] if route else None, {
        "chat": "--chat" in fields, "tools": "--tools" in fields, "profile": "--profile" in fields, "effort": effort,
    }


async def check_provider_command(session, fields):
    route, options = parse_provider_check(fields)
    return await check_provider(session, route, **options)


def provider_check_status(report):
    check, outcome = report.get("check"), report["status"]
    status = (_TOOL_LABELS.get(outcome) if check == "tools" else None)
    status = status or (_CHAT_LABELS.get(outcome) if check else None) or _CHECK_LABELS.get(outcome, "Status unavailable")
    if http := report.get("http_status"):
        status += f" · HTTP {http}"
    return status


def last_provider_probe_row(session, instance=None):
    meter = getattr(session, "_provider_probe_usage", None)
    if not isinstance(meter, ProviderProbeUsage):
        return None
    latest = (meter.latest.get(instance) if instance is not None else next(reversed(meter.latest.values()), None))
    if latest is None:
        return None
    route = latest["instance"] + (f":{latest['model']}" if latest.get("model") else "")
    if effort := latest.get("requested_effort"):
        route += f" · effort {effort}"
    return "Last provider probe · this run", f"{route} · {provider_check_status(latest)}"


def format_provider_check(report):
    check, outcome = report.get("check"), report["status"]
    status = provider_check_status(report)
    if "elapsed_ms" in report:
        status += f" · {report['elapsed_ms']:,} ms"
    lines = [f"Provider check · {report['instance']}", status,
             f"Credential source · {report['credential_source'] or 'unknown'}"]
    source = {"profile": "on-disk profile", "picker": "model picker configuration"}.get(
        report["configuration_source"], "loaded configuration",
    )
    lines.append(f"Settings tested · {source}")
    if origin := report.get("configured_origin"):
        lines.append(f"Configured origin · {origin}")
    if changes := report.get("pending_gateway_settings"):
        lines.append("Profile edits pending reload · " + ", ".join(changes))
    if model := report["model"]:
        classification = "" if check else " · " + report["model_listing"].replace("_", " ")
        lines.append(f"Model · {model}{classification}")
    if effort := report.get("requested_effort"):
        lines.append(f"Requested effort · {effort}")
    if levels := report.get("available_efforts"):
        lines.append(f"Available efforts · {', '.join(levels)}")
    if (count := report.get("listed_text_models")) is not None:
        lines.append(f"{count:,} text models in listing")
    if check == "tools":
        if outcome != "responded" and report.get("stage") == "tool_feedback":
            lines.append("Native call received · matching tool result sent")
        for row in report.get("rounds", ()):
            if counts := row["usage"]:
                phase = "Tool call" if row["stage"] == "tool_call" else "Tool feedback"
                lines.append(f"{phase} · provider-reported tokens · {_format_usage(counts)}")
    elif check == "chat":
        if report["inference"] == "text_received":
            lines.append("Assistant text received")
        elif report["inference"] == "no_text":
            lines.append("The response contained no assistant text.")
        if counts := report.get("usage"):
            lines.append("Provider-reported tokens · " + _format_usage(counts))
    else:
        lines.append("Inference untested. Model listings may be public.")
    return "\n".join(lines)


def _format_usage(counts):
    return " · ".join(f"{counts[key]:,} {label}" for key, label in
                      (("prompt_tokens", "input"), ("completion_tokens", "output"), ("total_tokens", "total"))
                      if key in counts)
