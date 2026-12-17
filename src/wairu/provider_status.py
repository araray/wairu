"""Offline route and provider diagnostics shared by Wairu clients."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

from wairu.credentials import (
    NEEDS_PROVIDER_KEY,
    CredentialError,
    ProviderStartupError,
    format_missing_provider_credential,
    provider_adapter_class,
    provider_adapter_names,
    provider_credential_env,
    provider_dependency_failure,
    provider_dependency_issue,
    provider_instance_name,
    provider_inventory,
)
from wairu.repl.model_catalog import MODEL_ID, catalog_status, format_catalog_status


_INITIALIZATION_COMPONENTS = {
    "configuration": ("configuration", "Check the effective profile with `wairu config validate`."),
    "storage": ("storage", "Check the configured session and vector backends and their dependencies."),
    "search": ("search", "Check the configured search providers and their dependencies."),
    "media": ("media", "Check the media settings and their provider configuration."),
    "runtimes": ("runtimes", "Check the runtime settings and their dependencies."),
    "routing": ("routing", "Check [routing] in the effective profile."),
    "sessions": ("sessions", "Check the configured session storage backend."),
    "embedding": ("embeddings", "Check the configured embedding backend and its dependencies."),
    "memory": ("memory", "Check the memory and embedding settings in the effective profile."),
    "grimoire": ("Grimoire", "Check the configured Grimoire packs and overlays."),
}


def _model_id(value):
    if (isinstance(value, str) and len(value) <= 256 and value != "default"
            and value.isprintable() and MODEL_ID.fullmatch(value) and "://" not in value):
        return value
    return None


def _route(provider, model):
    provider = provider_instance_name(provider)
    return {"provider": provider, "model": _model_id(model)} if provider else None


def llmcore_startup_diagnostic(failure: BaseException) -> dict | None:
    """Describe a known initialization failure without serializing its cause."""
    try:
        from llmcore.exceptions import InitializationError
    except ImportError:
        return None

    if not isinstance(failure, InitializationError) or failure.stage not in _INITIALIZATION_COMPONENTS:
        return None

    stage = failure.stage
    if stage == "configuration":
        from wairu.repl.startup_route import SavedProviderConfigurationChanged

        if isinstance(failure.__cause__, SavedProviderConfigurationChanged):
            return {
                "state": "saved_provider_configuration_changed",
                "stage": stage,
                "detail": SavedProviderConfigurationChanged.restore_detail,
            }
    component, advice = _INITIALIZATION_COMPONENTS[stage]
    fields = list(failure.fields)
    detail = f"Could not initialize {component}. {advice}"
    if fields:
        detail += f" Review {', '.join(fields)}."
    if stage == "storage":
        state = "storage_unavailable"
    elif fields or stage == "configuration":
        state = "startup_configuration_invalid"
    else:
        state = "startup_component_unavailable"
    return {"state": state, "stage": stage, "detail": detail, **({"config_fields": fields} if fields else {})}


def provider_startup_issue(session, provider: str | None, failure: BaseException) -> str:
    """Explain a local bootstrap failure without exposing raw provider errors."""
    if isinstance(failure, ProviderStartupError) and failure.requirement:
        return format_missing_provider_credential(failure.requirement)
    if dependency := provider_dependency_failure(failure):
        return str(dependency)
    if diagnostic := llmcore_startup_diagnostic(failure):
        return diagnostic["detail"]
    try:
        adapter_names = provider_adapter_names()
    except ImportError:
        return "Could not load llmcore. Check the Wairu installation."

    if (name := provider_instance_name(provider)) is None:
        return "Could not start the configured provider. Use /status providers or choose a route with /model."
    status_hint = f"Use /status providers {name} to check its configuration and key source."
    try:
        settings = provider_inventory(session, instance=name).get(name)
    except CredentialError:
        return f"Could not read the configuration for {name}. {status_hint}"
    if settings is None:
        return f"Provider instance {name} is missing from this profile. Use /provider to choose one."
    if settings["adapter"] not in adapter_names:
        return f"Provider instance {name} uses an unsupported adapter. {status_hint}"
    source = settings["credential"]
    if source in NEEDS_PROVIDER_KEY:
        variable = provider_credential_env(session, name)
        export = f" or export {variable} before starting Wairu" if variable else ""
        return f"{name} needs a usable API key. Use /auth add {name}{export}."
    return f"Could not start {name} (key source: {source or 'unknown'}). {status_hint}"


def session_provider_dependency_issue(session, name):
    """Read a known dependency failure for the active profile."""
    client = getattr(session, "_llmcore", None)
    if client is not None:
        if name not in client.get_available_providers():
            return provider_dependency_issue(client, name)
    elif dependency := getattr(session, "startup_provider_dependency", None):
        if dependency.dependency.get("provider") == name:
            return dependency
    return None


def _loaded_providers(session):
    if session is None:
        return None
    client = getattr(session, "_llmcore", None)
    if client is None:
        return set()
    try:
        return {name for value in client.get_available_providers() if (name := provider_instance_name(value))}
    except (AttributeError, TypeError, RuntimeError):
        return None


def _default_route(config):
    values = {}
    for section in ("llmcore", "wairu"):
        settings = config.get(section)
        if isinstance(settings, Mapping):
            values.update({key: settings[key] for key in ("default_provider", "default_model") if settings.get(key)})
    return _route(values.get("default_provider"), values.get("default_model"))


def _model_card(name, adapter, model, adapter_class):
    if not model or adapter_class is None:
        return None
    from llmcore.model_cards import get_model_card_registry

    registry = get_model_card_registry()
    namespace = getattr(adapter_class, "model_card_provider", None) or adapter
    for candidate in dict.fromkeys((name, namespace)):
        card = registry.get(candidate, model)
        if card is not None:
            return {
                "namespace": candidate,
                "tool_calling": card.capabilities.function_calling,
                "reasoning": card.capabilities.reasoning,
                "max_input_tokens": card.context.max_input_tokens if card.context else None,
            }
    return None


def provider_status(config_path=None, *, session=None, instance: str | None = None) -> dict:
    """Read configured settings, keyring metadata and any existing client inventory."""
    from wairu.config.resolver import resolve_config

    adapter_names = set(provider_adapter_names())
    if instance is not None:
        name = provider_instance_name(instance)
        if name is None:
            raise ValueError("Use a provider instance name with letters, digits, hyphens or underscores.")
        instance = name
    context = session if session is not None else SimpleNamespace(config_path=config_path)
    configured_default = _default_route(resolve_config(context.config_path).values)
    selected = None
    if session is not None:
        info = session.get_session_info()
        selected = _route(info.get("provider"), info.get("model"))
    loaded = _loaded_providers(session)
    config_error = None
    try:
        configured = provider_inventory(context, instance=instance)
    except CredentialError as exc:
        configured = {}
        config_error = str(exc)

    for route in (configured_default, selected):
        if route and route["model"] is None:
            route["model"] = _model_id(configured.get(route["provider"], {}).get("default_model"))

    try:
        from wairu.credentials import pending_gateway_changes

        pending = pending_gateway_changes(context, instance=instance)
    except (CredentialError, ImportError):
        pending = {}

    names = set(configured) | (loaded or set())
    if configured_default:
        names.add(configured_default["provider"])
    if selected and selected["provider"] != "pool":
        names.add(selected["provider"])
    if instance is not None:
        if instance not in names and instance not in adapter_names and config_error is None:
            raise ValueError("Provider instance is unavailable in the local inventory.")
        names = {instance}

    rows = []
    for name in sorted(names):
        settings = configured.get(name, {})
        adapter = settings.get("adapter", name if name in adapter_names else None)
        adapter_class = provider_adapter_class(adapter)
        default_model = _model_id(settings.get("default_model"))
        model = default_model
        for route in (configured_default, selected):
            if route and route["provider"] == name:
                model = route["model"]
        pending_info = settings.get("pending_gateway_settings") or pending.get(name)
        dependency = session_provider_dependency_issue(session, name) if loaded is not None and name not in loaded else None
        rows.append({
            "instance": name,
            "configured": None if config_error else name in configured,
            "adapter": adapter,
            "adapter_registered": adapter_class is not None,
            "responses_api": settings.get("responses_api"),
            "credential": settings.get("credential"),
            "loaded": None if loaded is None else name in loaded,
            "default_model": default_model,
            "model": model,
            "model_card": _model_card(name, adapter, model, adapter_class),
            "catalog": catalog_status(session, name) if session is not None else None,
            **({"dependency_required": dependency.dependency, "dependency_detail": str(dependency)}
               if dependency else {}),
            **({"pending_gateway_settings": pending_info}
               if loaded is not None and pending_info else {}),
        })
    return {
        "configured_default": configured_default,
        "selected_route": selected,
        "configuration_error": config_error,
        "backend": "untested",
        "providers": rows,
    }


def provider_status_args(args: str) -> str | None:
    parts = args.split()
    if len(parts) not in (1, 2) or parts[0].lower() != "providers":
        raise ValueError("Usage: /status providers [INSTANCE]")
    return parts[1] if len(parts) == 2 else None


def provider_status_rows(view: dict) -> list[tuple[str, str]]:
    rows = []
    for key, label in (("configured_default", "Configured default"), ("selected_route", "Session route")):
        if route := view[key]:
            rows.append((label, f"{route['provider']}:{route['model'] or 'default'}"))
    if view["configuration_error"]:
        rows.append(("Configuration", view["configuration_error"]))
    for row in view["providers"]:
        configured = {True: "configured", False: "not configured", None: "configuration unknown"}[row["configured"]]
        loaded = {True: "client loaded", False: "client not loaded", None: "client state unobserved"}[row["loaded"]]
        adapter = row["adapter"]
        if row["adapter_registered"]:
            adapter_label = f"{adapter} adapter"
        elif adapter:
            adapter_label = f"unsupported adapter {adapter}"
        else:
            adapter_label = "adapter unknown"
        credential = row["credential"] or "unknown"
        details = [adapter_label, configured, f"credentials: {credential}", loaded]
        if protocol := {"never": "OpenAI Chat Completions", "always": "OpenAI Responses",
                        "auto": "OpenAI API selected per request"}.get(row.get("responses_api")):
            details.append(protocol)
        if row["model"]:
            details.append(row["model"])
            if card := row["model_card"]:
                tools = "yes" if card["tool_calling"] else "no"
                reasoning = "yes" if card["reasoning"] else "no"
                details.append(f"model card tools: {tools}, reasoning: {reasoning}")
                if card["max_input_tokens"]:
                    details.append(f"{card['max_input_tokens']:,} input tokens")
            else:
                details.append("model card unavailable")
        if catalog := row.get("catalog"):
            details.append(format_catalog_status(catalog))
        rows.append((row["instance"], " · ".join(details)))
        if dependency := row.get("dependency_detail"):
            rows.append(("Provider dependency", dependency))
        if changes := row.get("pending_gateway_settings"):
            rows.append(("Pending reload", ", ".join(changes) + " · Use /reload"))
    rows.append(("Backend", "Authentication and reachability untested by this command"))
    return rows
