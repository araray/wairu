"""Live and advisory saved model catalogs for configured llmcore providers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from wairu.repl.catalog_cache import (
    CATALOG_CAPABILITIES,
    CATALOG_RATE_LABELS,
    CatalogModelDetails,
    SavedCatalog,
    cache_profile,
    catalog_token_rates,
    read_saved_catalogs,
    write_saved_catalog,
)
from wairu.router import EFFORTS

_INSTANCE = re.compile(r"[\w.-]+")
MODEL_ID = re.compile(r"[^\s?#\x00-\x1f\x7f]+")
CHAT_TYPES = frozenset({"chat", "multimodal"})
# These adapter listings reach the configured API and surface failures.
_LIVE_ADAPTERS = frozenset({"openai", "openrouter", "deepseek", "kimi", "moonshot", "vllm",
                            "xai", "together", "groq", "mistral"})
_SCOPE_FIELDS = ("base_url", "host", "backend", "transport", "responses_api", "api_key_env_var", "wairu_auth",
                 "organization", "project", "location", "region", "vertex_ai", "openrouter_backend")
_OPENROUTER_POLICY = ("provider_preferences", "guarded_endpoint")
_OPENAI_SCOPE_ENV = (("base_url", "OPENAI_BASE_URL"), ("organization", "OPENAI_ORG_ID"),
                     ("project", "OPENAI_PROJECT_ID"))
_SCOPE_ENV = {
    "anthropic": (("base_url", "ANTHROPIC_BASE_URL"),),
    "commandcode": (("base_url", "CMD_BASE_URL"),),
    "ollama": (("host", "OLLAMA_HOST"),),
    "typesafe": (("base_url", "TYPESAFE_BASE_URL"),),
    **dict.fromkeys(("openai", "openrouter", "xai", "together", "groq"), _OPENAI_SCOPE_ENV),
}
_DISCOVERY_TIMEOUT = 20
_PARALLEL_DISCOVERIES = 4
_CHANGE_SAMPLE = 12


@dataclass(frozen=True)
class ModelCatalog:
    scope: str
    models: dict[str, tuple[str, ...] | None]
    observed_at: int | None = None
    saved: bool = False
    details: dict[str, CatalogModelDetails] = field(default_factory=dict)
    refresh: CatalogRefresh | None = None


@dataclass(frozen=True)
class CatalogRefresh:
    provider: str
    count: int = 0
    added_models: tuple[str, ...] = ()
    removed_models: tuple[str, ...] = ()
    revised_models: tuple[tuple[str, tuple[str, ...]], ...] = ()
    problem: str = ""
    note: str = ""

    def __str__(self) -> str:
        if self.problem:
            return f"{self.provider} · {self.problem}"
        summary = (f"{self.provider} · {self.count} listed by provider · "
                   f"{len(self.added_models)} added, {len(self.removed_models)} removed")
        if self.revised_models:
            summary += f", {len(self.revised_models)} updated"
        return summary + (f" · {self.note}" if self.note else "")

    def changes(self, *, limit=_CHANGE_SAMPLE, show_overflow=True) -> tuple[str, ...]:
        lines = []
        for label, rows in (("Added", self.added_models), ("Removed", self.removed_models), ("Updated", self.revised_models)):
            for row in rows[:limit]:
                model, detail = row if isinstance(row, tuple) else (row, ())
                lines.append(" · ".join((f"{label} {model}", *detail)))
            if show_overflow and len(rows) > limit:
                lines.append(f"{len(rows) - limit} more {label.lower()}")
        return tuple(lines)

    def report(self) -> str:
        return "\n".join((str(self), *self.changes()))


def _revised_model(model, previous, models, details):
    baseline = previous.details.get(model) or CatalogModelDetails((), None, None)
    observed = details.get(model) or CatalogModelDetails((), None, None)
    changes = []
    for label, before, after in (
        ("context", baseline.context_tokens, observed.context_tokens),
        ("output", baseline.output_tokens, observed.output_tokens),
    ):
        if before != after:
            changes.append(f"{label} {_token_limit(before)} → {_token_limit(after)}")
    if observed.capabilities != baseline.capabilities:
        changes.append(f"capabilities {_advertised(baseline.capabilities)} → {_advertised(observed.capabilities)}")
    old_rates, new_rates = dict(baseline.token_rates), dict(observed.token_rates)
    for rate_key, label in CATALOG_RATE_LABELS.items():
        before, after = old_rates.get(rate_key, "unlisted"), new_rates.get(rate_key, "unlisted")
        if before != after:
            changes.append(f"{label} USD/1M tokens {before} → {after}")
    before, after = previous.models[model], models[model]
    if not previous.saved and before != after:
        changes.append(f"effort {_advertised(before)} → {_advertised(after)}")
    return tuple(changes)


def _token_limit(tokens):
    return f"{tokens:,} tokens" if tokens is not None else "unlisted"


def _advertised(values):
    if values is None:
        return "unlisted"
    return ", ".join(values) or "none advertised"


def _active_catalog_notice(session, provider, client, removed, revised, models):
    if client is not getattr(session, "_llmcore", None) or provider != getattr(session, "provider", None):
        return ""
    model = getattr(session, "model", None)
    if model in removed:
        return f"Selected model {model} was removed from the listing. Use /model to choose another route."
    effort = getattr(session, "reasoning_effort", None)
    allowed = models.get(model)
    if (effort is not None and getattr(session, "listed_effort_required", False) is True
            and allowed is not None and effort not in allowed):
        return f"Selected effort {effort} was removed for {model}. Use /effort to review choices."
    if any(model == identifier for identifier, _ in revised):
        return f"Listing metadata changed for the selected model {model}."
    return ""


def _configured(config):
    providers = config.get("providers", {}) if config is not None else {}
    if not isinstance(providers, Mapping):
        return {}
    return {name.lower(): dict(settings) for name, settings in providers.items()
            if isinstance(name, str) and _INSTANCE.fullmatch(name) and isinstance(settings, dict)}


def _adapter(name, settings):
    return str(settings.get("type", name)).lower()


def _catalog_scope(name, settings):
    adapter = _adapter(name, settings)
    scope = [name, adapter, *(settings.get(key) for key in _SCOPE_FIELDS)]
    scope.extend(settings.get(field) or os.getenv(env) for field, env in _SCOPE_ENV.get(adapter, ()))
    if adapter == "openrouter":
        policy = {key: settings[key] for key in _OPENROUTER_POLICY if settings.get(key)}
        if policy:
            scope.append(json.dumps(policy, default=str, sort_keys=True))
    if adapter == "commandcode" and str(settings.get("messages_api")).lower() == "all":
        scope.append({"messages_api": "all"})
    return hashlib.sha256(json.dumps(scope, default=str).encode()).hexdigest()


def provider_config_scope(client, name) -> str | None:
    """Identify the configured adapter and destination without resolving credentials."""
    return configured_provider_scope(getattr(client, "config", {}), name)


def configured_provider_scope(config, name) -> str | None:
    settings = _configured(config).get(name)
    return _catalog_scope(name, settings) if settings is not None else None


def openrouter_policy_scope(client, name) -> str | None:
    settings = _configured(getattr(client, "config", {})).get(name)
    if settings and _adapter(name, settings) == "openrouter" and any(settings.get(key) for key in _OPENROUTER_POLICY):
        return _catalog_scope(name, settings)
    return None


def session_provider_scope(session, name) -> str | None:
    settings = _configured(_catalog_config(session, None)).get(name)
    return _catalog_scope(name, settings) if settings is not None else None


def require_provider_scopes(config, scopes) -> None:
    providers = _configured(config)
    for name, scope in scopes.items():
        if name not in providers or _catalog_scope(name, providers[name]) != scope:
            raise ValueError(f"Saved route for {name} has a different provider configuration. Choose the route again.")


def _current_catalog(session, name, client):
    snapshot = getattr(session, "_model_catalogs", {}).get(name)
    if snapshot is not None:
        client = client if client is not None else getattr(session, "_llmcore", None)
        scope = (provider_config_scope(client, name) if client is not None
                 else getattr(session, "_completion_catalog_scopes", {}).get(name))
        if snapshot.scope == scope:
            return snapshot
    return None


def has_current_catalog(session, name, client=None) -> bool:
    snapshot = _current_catalog(session, name, client)
    return snapshot is not None and not snapshot.saved


def discovered_models(session, name, client=None) -> frozenset[str]:
    snapshot = _current_catalog(session, name, client)
    return frozenset(snapshot.models) if snapshot is not None else frozenset()


def catalog_status(session, name, client=None) -> dict | None:
    snapshot = _current_catalog(session, name, client)
    if snapshot is None:
        return None
    return {"source": "saved listing" if snapshot.saved else "listed by provider", "count": len(snapshot.models),
            "observed_at": (datetime.fromtimestamp(snapshot.observed_at, timezone.utc).isoformat()
                            if snapshot.observed_at is not None else None)}


def last_catalog_refresh(session, name, client=None) -> CatalogRefresh | None:
    snapshot = _current_catalog(session, name, client)
    return snapshot.refresh if snapshot is not None else None


def format_catalog_status(status: dict) -> str:
    count = status["count"]
    text = f"{count} {'model' if count == 1 else 'models'} · {status['source']}"
    if at := status["observed_at"]:
        text += f" · fetched {at}"
    return text


def discovered_efforts(session, name, model, client=None) -> tuple[str, ...] | None:
    """Return explicit effort choices, including an empty set for no advertised reasoning."""
    snapshot = _current_catalog(session, name, client)
    return snapshot.models.get(model) if snapshot is not None and not snapshot.saved else None


def discovered_model_details(session, name, client=None) -> dict[str, CatalogModelDetails]:
    snapshot = _current_catalog(session, name, client)
    return snapshot.details if snapshot is not None else {}


def _catalog_refresh_starts(session) -> dict[str, int]:
    starts = getattr(session, "_catalog_refresh_starts", None)
    if starts is None:
        starts = session._catalog_refresh_starts = {}
    return starts


async def invalidate_catalog(session, name):
    invalidated_ns = time.time_ns()
    _catalog_refresh_starts(session)[name] = invalidated_ns
    catalogs = getattr(session, "_model_catalogs", None)
    if catalogs is not None:
        catalogs.pop(name, None)
    if profile := getattr(session, "_catalog_cache_profile", None):
        await asyncio.to_thread(write_saved_catalog, profile, name, invalidated_ns, None)


def _catalog_config(session, client):
    client = client if client is not None else getattr(session, "_llmcore", None)
    if client is not None:
        return client.config

    from wairu.credentials import _load_provider_config

    return _load_provider_config(session)


def restore_catalogs(session) -> None:
    """Load local suggestions once before the terminal enables completion."""
    from wairu.credentials import configured_providers

    try:
        config = _catalog_config(session, None)
        profile = cache_profile(session.config_path)
    except Exception:
        return
    session._catalog_cache_profile = profile
    scopes = {name: _catalog_scope(name, settings) for name, settings in _configured(config).items()}
    session._completion_catalog_scopes = scopes
    if session._llmcore is None:
        session._completion_providers = configured_providers(session, config=config)
    for name, snapshot in read_saved_catalogs(profile, scopes).items():
        session._model_catalogs.setdefault(name, ModelCatalog(
            snapshot.scope, dict.fromkeys(snapshot.ids), snapshot.observed_at, saved=True, details=snapshot.details,
        ))


def _advertised_efforts(metadata) -> tuple[str, ...] | None:
    if "reasoning" not in metadata:
        return None
    reasoning = metadata["reasoning"]
    if not isinstance(reasoning, Mapping) or "supported_efforts" not in reasoning:
        return ()
    levels = reasoning["supported_efforts"]
    mandatory = reasoning.get("mandatory", False)
    if type(mandatory) is not bool or (levels is not None and not isinstance(levels, (list, tuple))):
        return ()
    return tuple(effort for effort in EFFORTS
                 if (levels is None or effort in levels) and (effort != "none" or not mandatory))


def _text_models(details, namespaces, *, native_openrouter, card_summaries=None):
    if card_summaries is None:
        from llmcore.model_cards import get_model_card_registry

        registry = get_model_card_registry()
        card_summaries = (card for namespace in namespaces for card in registry.list_cards(provider=namespace))
    cards = {card.model_id: card for card in card_summaries}
    models = {}
    metadata = {}
    for row in details:
        if row.model_type not in CHAT_TYPES or not MODEL_ID.fullmatch(row.id) or not row.id.isprintable():
            continue
        outputs = row.metadata.get("output_modalities")
        if isinstance(outputs, (list, tuple)) and outputs and "text" not in outputs:
            continue
        card = cards.get(row.id)
        if card is None or (card.model_type in CHAT_TYPES and getattr(card, "status", None) != "retired"):
            models[row.id] = _advertised_efforts(row.metadata) if native_openrouter else None
            capabilities = tuple(cap for cap in CATALOG_CAPABILITIES if getattr(row, f"supports_{cap}", None) is True)
            context = CatalogModelDetails.bounded_limit(row.context_length)
            output = CatalogModelDetails.bounded_limit(row.max_output_tokens)
            rates = catalog_token_rates(row.metadata.get("pricing"), per_token=True) if native_openrouter else ()
            if capabilities or context is not None or output is not None or rates:
                metadata[row.id] = CatalogModelDetails(capabilities, context, output, rates)
    return models, metadata


def _runtime_vllm_provider(client, name, settings):
    from wairu.credentials import compatible_provider_needs_key

    if client is None or _adapter(name, settings) != "vllm" or name not in client.get_available_providers():
        return None
    from llmcore.providers.vllm_provider import VLLMProvider

    instance = client.get_provider(name)
    if (isinstance(instance, VLLMProvider)
            and _catalog_scope(name, instance.config) == _catalog_scope(name, settings)
            and not compatible_provider_needs_key(instance)):
        return instance
    return None


async def _fetch(name, settings, *, client=None, session_keys=None):
    from llmcore.providers.base import adapter_name
    from llmcore.providers.openai_provider import OpenAIProvider
    from llmcore.providers.openrouter_provider import OPENROUTER_BASE_URL

    from wairu.credentials import open_provider_instance, require_compatible_provider_key

    adapter = _adapter(name, settings)
    base_url = settings.get("base_url") or OPENROUTER_BASE_URL
    custom_openrouter = adapter == "openrouter" and base_url.rstrip("/") != OPENROUTER_BASE_URL.rstrip("/")
    async with AsyncExitStack() as stack:
        # vLLM stores reported model limits on the provider that fetched them.
        runtime = _runtime_vllm_provider(client, name, settings)
        instance = runtime
        if instance is None:
            instance = await stack.enter_async_context(open_provider_instance(name, settings, session_keys=session_keys))
        require_compatible_provider_key(instance)
        async with asyncio.timeout(_DISCOVERY_TIMEOUT):
            if runtime is not None:
                # vLLM can adopt the first listed model when no default was configured.
                default_model = runtime.default_model
                try:
                    details = await runtime.get_models_details()
                finally:
                    runtime.default_model = default_model
            elif custom_openrouter:
                # The native public OpenRouter catalog is independent of base_url.
                details = await OpenAIProvider.get_models_details(instance)
            else:
                details = await instance.get_models_details()
        namespaces = dict.fromkeys((adapter, adapter_name(instance), name))
        listing = getattr(client, "list_chat_model_cards", None)
        cards = listing(runtime) if listing is not None and runtime is not None else None
        return _text_models(
            details, namespaces, native_openrouter=adapter == "openrouter" and not custom_openrouter,
            card_summaries=cards,
        )


def native_openrouter_catalog_settings(instance) -> dict | None:
    """Bind the public listing only to instances serving the official destination."""
    from llmcore.providers.openrouter_provider import OPENROUTER_BASE_URL, OpenRouterProvider

    if isinstance(instance, OpenRouterProvider):
        settings = instance.config
        if (settings.get("base_url") or OPENROUTER_BASE_URL).rstrip("/") == OPENROUTER_BASE_URL.rstrip("/"):
            return {**settings, "type": "openrouter"}
    return None


async def native_openrouter_efforts(client, routes: set[tuple[str, str]]) -> dict:
    """Read admitted instances' shared public listing without touching their chat caches."""
    official = {
        name: settings for name in sorted({provider for provider, _ in routes})
        if (settings := native_openrouter_catalog_settings(client.get_provider(name))) is not None
    }
    if not official:
        return {}
    name, settings = next(iter(official.items()))
    try:
        models, _ = await _fetch(name, settings)
    except Exception as exc:
        raise ValueError(f"Could not verify OpenRouter reasoning levels. {_listing_problem(exc)}") from None
    return {(provider, model): models.get(model) for provider, model in routes if provider in official}


def listing_failure(exc):
    """Classify a catalog error without rendering the exception or response body."""
    status = None
    timed_out = connection = False
    current = exc
    for _ in range(6):
        if not isinstance(current, BaseException):
            break
        code = getattr(current, "status_code", None) or getattr(getattr(current, "response", None), "status_code", None)
        if type(code) is int and 400 <= code <= 599:
            status = code
            break
        timed_out |= isinstance(current, TimeoutError) or type(current).__name__ in {"APITimeoutError", "ConnectTimeout", "ReadTimeout"}
        connection |= isinstance(current, OSError) or type(current).__name__ in {"APIConnectionError", "ConnectError"}
        current = current.__cause__ or current.__context__
    if status == 401:
        return "authentication_rejected", status
    if status == 403:
        return "access_denied", status
    if status == 404:
        return "listing_unavailable", status
    if status == 429:
        return "rate_limited", status
    if status is not None:
        return ("provider_error" if status >= 500 else "request_rejected"), status
    if timed_out:
        return "timed_out", None
    if connection:
        return "connection_failed", None
    return "failed", None


def _listing_problem(exc):
    _, status = listing_failure(exc)
    if status in (401, 403):
        return "Model listing was rejected. Check /auth."
    if status == 404:
        return "The configured endpoint has no model listing."
    if status == 429:
        return "The provider rate-limited model listing."
    return "Could not load models from the configured provider."


async def refresh_catalogs(session, name: str | None = None, *, client=None) -> tuple[CatalogRefresh, ...]:
    """Replace each successful provider inventory and retain earlier results on failure."""
    from wairu.credentials import NEEDS_PROVIDER_KEY, credential_states

    if name is not None and not _INSTANCE.fullmatch(name):
        raise ValueError("Use /provider refresh [INSTANCE].")
    started_ns = time.time_ns()
    client = client if client is not None else getattr(session, "_llmcore", None)
    try:
        config = _configured(await asyncio.to_thread(_catalog_config, session, client))
    except Exception:
        raise ValueError("Could not read the effective provider configuration.") from None
    name = name.lower() if name is not None else None
    if name is not None and name not in config:
        raise ValueError("Unknown configured provider instance.")
    if not config:
        raise ValueError("No provider instances are configured.")
    if getattr(session, "_llmcore", None) is None:
        session._completion_catalog_scopes = {provider: _catalog_scope(provider, settings)
                                              for provider, settings in config.items()}
    if name is not None and _adapter(name, config[name]) not in _LIVE_ADAPTERS:
        return (CatalogRefresh(name, problem="Live catalog is unavailable for this adapter. Bundled models are still available."),)
    candidates = [name] if name is not None else [
        provider for provider, settings in sorted(config.items())
        if _adapter(provider, settings) in _LIVE_ADAPTERS
        and (_adapter(provider, settings) != "vllm" or settings.get("base_url"))
    ]
    states = await asyncio.to_thread(credential_states, session, config={"providers": config}, instances=candidates)
    batches = asyncio.Semaphore(_PARALLEL_DISCOVERIES)
    catalogs = session._model_catalogs
    starts = _catalog_refresh_starts(session)
    profile = getattr(session, "_catalog_cache_profile", None)

    async def refresh(provider):
        settings = config[provider]
        if states.get(provider) in NEEDS_PROVIDER_KEY:
            return CatalogRefresh(provider, problem=f"Credentials required. Use /auth add {provider} or /auth session {provider}.")
        superseded = CatalogRefresh(provider, problem="A newer refresh or credential change superseded this listing.")
        if starts.get(provider, 0) > started_ns:
            return superseded
        starts[provider] = started_ns
        async with batches:
            if starts[provider] != started_ns:
                return superseded
            scope = _catalog_scope(provider, settings)
            try:
                models, details = await _fetch(provider, settings, client=client,
                                               session_keys=getattr(session, "_session_provider_keys", None))
            except TimeoutError:
                return CatalogRefresh(provider, problem="Model listing timed out.")
            except Exception as exc:
                return CatalogRefresh(provider, problem=_listing_problem(exc))
        if starts[provider] != started_ns:
            return superseded
        previous = catalogs.get(provider)
        if previous is not None and previous.scope != scope:
            previous = None
        old_models = previous.models.keys() if previous is not None else set()
        added = tuple(sorted(models.keys() - old_models))
        removed = tuple(sorted(old_models - models.keys()))
        revised = tuple((model, changes) for model in sorted(models.keys() & old_models)
                        if (changes := _revised_model(model, previous, models, details)))
        observed_at = int(time.time())
        snapshot = catalogs[provider] = ModelCatalog(scope, models, observed_at, details=details)
        notes = []
        if profile and states.get(provider) != "session key":
            saved = SavedCatalog(scope, observed_at, tuple(models), details)
            if not await asyncio.to_thread(write_saved_catalog, profile, provider, started_ns, saved):
                notes.append("Listing available for this run")
            if starts[provider] != started_ns:
                return superseded
        if notice := _active_catalog_notice(session, provider, client, removed, revised, models):
            notes.append(notice)
        result = CatalogRefresh(provider, len(models), added, removed, revised, note=" · ".join(notes))
        catalogs[provider] = replace(snapshot, refresh=result)
        return result

    names = candidates if name is not None else [
        provider for provider in candidates
        if states.get(provider) in {"configured key", "environment", "saved", "session key", "local", "no key required"}
    ]
    if not names:
        raise ValueError("No configured providers with live listing and available credentials. Check /provider list.")
    return tuple(await asyncio.gather(*(refresh(provider) for provider in names)))
