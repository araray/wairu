"""Explicit, read-only catalog connectivity checks for one configured route."""

import asyncio
from datetime import datetime, timezone
from time import monotonic

from wairu.credentials import NEEDS_PROVIDER_KEY, provider_instance_name, provider_inventory
from wairu.repl.model_catalog import MODEL_ID, _LIVE_ADAPTERS, _catalog_config, _fetch, listing_failure
from wairu.repl.route_picker import split_model_reference

_USAGE = "Use /provider check [INSTANCE[:MODEL]]."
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


def _target(session, providers, reference):
    if reference is None:
        if getattr(getattr(session, "_router", None), "enabled", False):
            raise ValueError("Choose an exact instance with /provider check INSTANCE[:MODEL] when routing is automatic.")
        info = session.get_session_info()
        name, model = provider_instance_name(info.get("provider")), info.get("model")
        if name in (None, "pool", "default"):
            raise ValueError(_USAGE)
        if model == "default":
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


async def check_provider(session, reference=None) -> dict:
    """Probe the effective provider with an isolated adapter and keep the result local."""
    from wairu.credentials import _provider_entries

    try:
        config = await asyncio.to_thread(_catalog_config, session, getattr(session, "_llmcore", None))
    except Exception:
        raise ValueError("Could not read the effective provider configuration.") from None
    providers = _provider_entries(config)
    name, model = _target(session, providers, reference)
    inventory = await asyncio.to_thread(provider_inventory, session, instance=name, config=config)
    provider = inventory[name]
    report = {"schema": "wairu.provider.check.v1", "instance": name, "adapter": provider["adapter"],
              "credential_source": provider["credential"], "model": model, "model_listing": "untested",
              "inference": "untested"}
    if provider["adapter"] not in _LIVE_ADAPTERS:
        return {**report, "status": "unsupported"}
    if provider["credential"] in NEEDS_PROVIDER_KEY:
        return {**report, "status": "missing_credentials"}

    started = monotonic()
    try:
        # A catalog refresh may reuse the active vLLM adapter to learn context
        # limits. An inspection leaves that adapter and the catalog untouched.
        models, _ = await _fetch(name, providers[name], session_keys=getattr(session, "_session_provider_keys", None))
    except Exception as exc:
        status, http_status = listing_failure(exc)
        outcome = {"status": status, **({"http_status": http_status} if http_status is not None else {})}
    else:
        listing = "listed" if model in models else "not_listed" if model is not None else "no_model_selected"
        outcome = {"status": "responded", "model_listing": listing, "listed_text_models": len(models)}
    return {**report, **outcome, "elapsed_ms": round((monotonic() - started) * 1000),
            "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


async def check_provider_command(session, fields):
    if len(fields) > 1 or any(field.startswith("--") for field in fields):
        raise ValueError(_USAGE)
    return await check_provider(session, fields[0] if fields else None)


def format_provider_check(report):
    status = _CHECK_LABELS[report["status"]]
    if http := report.get("http_status"):
        status += f" · HTTP {http}"
    if "elapsed_ms" in report:
        status += f" · {report['elapsed_ms']:,} ms"
    lines = [f"Provider check · {report['instance']}", status,
             f"Credential source · {report['credential_source'] or 'unknown'}"]
    if model := report["model"]:
        classification = report["model_listing"].replace("_", " ")
        lines.append(f"Model · {model} · {classification}")
    if (count := report.get("listed_text_models")) is not None:
        lines.append(f"{count:,} text models in listing")
    lines.append("Inference untested. Model listings may be public.")
    return "\n".join(lines)
