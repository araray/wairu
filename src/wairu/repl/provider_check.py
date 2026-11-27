"""Explicit catalog and chat diagnostics for one configured provider instance."""

import asyncio
from datetime import datetime, timezone
from time import monotonic

from wairu.credentials import (
    NEEDS_PROVIDER_KEY, CredentialError, _load_provider_config, _origin, _provider_entries,
    provider_instance_name, provider_inventory,
)
from wairu.repl.model_catalog import (
    EFFORTS, MODEL_ID, _LIVE_ADAPTERS, _fetch, listing_failure, native_openrouter_catalog_settings,
)
from wairu.repl.route_picker import instance_effort_choices, provider_effort_options, split_model_reference

_USAGE = "Use /provider check [INSTANCE[:MODEL]] [--chat [--effort LEVEL]] [--profile]."
_CHAT_TIMEOUT = 20
_CHAT_MAX_TOKENS = 64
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


async def _chat_probe(name, model, settings, session_keys, effort):
    from collections.abc import Mapping

    from llmcore.models import Message

    from wairu.credentials import open_provider_instance, require_compatible_provider_key

    # Disable transport retries where the adapter exposes this setting. The
    # pinned instance uses its ordinary protocol and model parameter handling.
    settings = {**settings, "max_retries": 0}
    if effort is not None:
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
            options = {limit: _CHAT_MAX_TOKENS}
            if effort is not None:
                from llmcore.model_cards import get_model_card_registry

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
                options.update(provider_effort_options(instance, effective, effort))
            response = await instance.chat_completion(
                [Message(role="user", content="Reply with OK.")], model=effective, stream=False, tools=None,
                **options,
            )
    if not isinstance(response, Mapping) or not isinstance(choices := response.get("choices"), list) or not choices:
        return {"status": "failed"}
    top = choices[0]
    message = top.get("message") if isinstance(top, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    has_text = isinstance(content, str) and bool(content.strip())
    result = {"status": "responded", "inference": "text_received" if has_text else "no_text",
              **({"model": effective} if model is None else {})}
    if isinstance(usage := response.get("usage"), Mapping):
        result["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                           if type(usage.get(key)) is int and 0 <= usage[key] <= 2**31 - 1}
    return result


async def check_provider(session, reference=None, *, chat=False, profile=False, effort=None) -> dict:
    """Probe the effective provider with an isolated adapter and keep the result local."""
    if effort is not None and (not chat or effort not in _PROBE_EFFORTS):
        raise ValueError(f"Use --effort with a chat probe. Choose one of {', '.join(_PROBE_EFFORTS)}.")
    if chat and (getattr(session, "_recorded_budget", None) or getattr(session, "recorded_pool_name", None)):
        raise ValueError("This conversation uses a spending budget or model pool. Use its regular chat for a metered test.")
    client = getattr(session, "_llmcore", None)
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
              "configuration_source": "profile" if use_profile else "loaded",
              "credential_source": provider["credential"], "model": model, "model_listing": "untested",
              "inference": "untested"}
    if url := settings.get("base_url"):
        try:
            report["configured_origin"] = _origin(url)
        except CredentialError:
            pass
    if changes := provider.get("pending_gateway_settings"):
        report["pending_gateway_settings"] = changes
    if chat:
        report["check"] = "chat"
        if effort is not None:
            report["requested_effort"] = effort
    if (not chat and provider["adapter"] not in _LIVE_ADAPTERS) or provider["adapter"] is None:
        return {**report, "status": "unsupported"}
    if provider["credential"] in NEEDS_PROVIDER_KEY:
        return {**report, "status": "missing_credentials"}

    started = monotonic()
    try:
        keys = getattr(session, "_session_provider_keys", None)
        if chat:
            outcome = await _chat_probe(name, model, settings, keys, None if effort == "default" else effort)
        else:
            # A refresh can update an active adapter. A probe uses an isolated instance.
            models, _ = await _fetch(name, settings, session_keys=keys)
            listing = "listed" if model in models else "not_listed" if model is not None else "no_model_selected"
            outcome = {"status": "responded", "model_listing": listing, "listed_text_models": len(models)}
    except Exception as exc:
        status, http_status = listing_failure(exc)
        if chat and status == "listing_unavailable":
            status = "route_not_found"
        outcome = {"status": status, **({"http_status": http_status} if http_status is not None else {})}
    return {**report, **outcome, "elapsed_ms": round((monotonic() - started) * 1000),
            "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


async def check_provider_command(session, fields):
    flags = {"--chat", "--profile"}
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
    return await check_provider(session, route[0] if route else None, chat="--chat" in fields,
                                profile="--profile" in fields, effort=effort)


def format_provider_check(report):
    chat = report.get("check") == "chat"
    status = (_CHAT_LABELS.get(report["status"]) if chat else None) or _CHECK_LABELS[report["status"]]
    if http := report.get("http_status"):
        status += f" · HTTP {http}"
    if "elapsed_ms" in report:
        status += f" · {report['elapsed_ms']:,} ms"
    lines = [f"Provider check · {report['instance']}", status,
             f"Credential source · {report['credential_source'] or 'unknown'}"]
    source = "on-disk profile" if report["configuration_source"] == "profile" else "loaded configuration"
    lines.append(f"Settings tested · {source}")
    if origin := report.get("configured_origin"):
        lines.append(f"Configured origin · {origin}")
    if changes := report.get("pending_gateway_settings"):
        lines.append("Profile edits pending reload · " + ", ".join(changes))
    if model := report["model"]:
        classification = "" if chat else " · " + report["model_listing"].replace("_", " ")
        lines.append(f"Model · {model}{classification}")
    if effort := report.get("requested_effort"):
        lines.append(f"Requested effort · {effort}")
    if levels := report.get("available_efforts"):
        lines.append(f"Available efforts · {', '.join(levels)}")
    if (count := report.get("listed_text_models")) is not None:
        lines.append(f"{count:,} text models in listing")
    if chat:
        if report["inference"] == "text_received":
            lines.append("Assistant text received")
        elif report["inference"] == "no_text":
            lines.append("The response contained no assistant text.")
        if counts := report.get("usage"):
            tokens = (f"{counts[key]:,} {label}" for key, label in
                      (("prompt_tokens", "input"), ("completion_tokens", "output"), ("total_tokens", "total"))
                      if key in counts)
            lines.append("Provider-reported tokens · " + " · ".join(tokens))
    else:
        lines.append("Inference untested. Model listings may be public.")
    return "\n".join(lines)
