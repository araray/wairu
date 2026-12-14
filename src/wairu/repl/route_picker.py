"""Local model selection shared by the terminal and AVUI."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Collection
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any

from wairu.credentials import NEEDS_PROVIDER_KEY, provider_dependency_issue
from wairu.provider_status import session_provider_dependency_issue
from wairu.repl.catalog_cache import CATALOG_RATE_LABELS
from wairu.repl.model_catalog import (
    CHAT_TYPES,
    EFFORTS,
    MODEL_ID,
    catalog_status,
    discovered_efforts,
    discovered_model_details,
    discovered_models,
    format_catalog_status,
    has_current_catalog,
    native_openrouter_catalog_settings,
    provider_config_scope,
    refresh_catalogs,
    session_provider_scope,
)

_INSTANCE = re.compile(r"[\w.-]+")
_PAGE = 24
_DIM = "\x1b[2m"
_DIM_RESET = "\x1b[22m"
_CARD_LABELS = {"builtin": "bundled card", "user": "local card", "api": "API card"}
_CAPABILITY_FILTERS = "has:tools, has:vision, has:schemas, has:reasoning"


@dataclass(frozen=True)
class RouteChoice:
    provider: str
    model: str
    effort: str | None = None

    def __str__(self) -> str:
        return f"{self.provider}:{self.model} · effort {self.effort or 'default'}"


@dataclass(frozen=True)
class ProviderChoice:
    name: str
    credential: str
    profile_pending: bool = False
    upstream_endpoint: str | None = None
    sdk_missing: bool = False

    @property
    def needs_key(self) -> bool:
        return not self.sdk_missing and self.credential in NEEDS_PROVIDER_KEY

    @property
    def credential_label(self) -> str:
        if self.sdk_missing:
            return "SDK missing"
        return self.credential + (" · add key" if self.needs_key else "")

    def __str__(self) -> str:
        if self.profile_pending:
            return f"{self.name} · profile changes pending /reload"
        endpoint = f" · OpenRouter {self.upstream_endpoint}" if self.upstream_endpoint else ""
        return f"{self.name}{endpoint} · {self.credential_label}"

    @property
    def subdued(self) -> bool:
        return self.profile_pending or self.sdk_missing or self.needs_key or self.credential == "external setup"


@dataclass(frozen=True)
class LocalModelRoute:
    provider: ProviderChoice
    capabilities: tuple[str, ...]


def current_route(session) -> RouteChoice:
    info = session.get_session_info()
    return RouteChoice(info["provider"], info["model"], getattr(session, "reasoning_effort", None))


def _provider(llm, name):
    if name not in llm.get_available_providers():
        if dependency := provider_dependency_issue(llm, name):
            raise dependency
        raise ValueError("Provider is unavailable. Check its credentials with /auth or its local configuration.")
    return llm, llm.get_provider(name)


def _card(llm, provider, model):
    if lookup := getattr(llm, "get_chat_model_card", None):
        card = lookup(provider, model)
    else:
        card = llm.get_model_card(provider.get_name(), model)
    # Some named OpenAI instances report their configured name as their model-card namespace.
    if card is None and _adapter(provider) == "openai" and provider.get_name() != "openai":
        return llm.get_model_card("openai", model)
    return card


def _model_capabilities(card) -> tuple[str, ...]:
    if card is None:
        return ()
    caps = card.capabilities
    return tuple(label for label, supported in (
        ("tools", caps.function_calling or caps.tool_use),
        ("vision", caps.vision),
        ("schemas", caps.structured_output),
        ("reasoning", caps.reasoning),
    ) if supported)


def _catalog_capabilities(card, details) -> tuple[str, ...]:
    if card is not None:
        return _model_capabilities(card)
    return details.capabilities if details is not None else ()


def _listing_rates(details) -> str | None:
    if details is None or not details.token_rates:
        return None
    rates = dict(details.token_rates)
    parts = [f"{rates[field]} {label}" if field in rates else f"{label} unlisted"
             for field, label in CATALOG_RATE_LABELS.items() if field in ("prompt", "completion") or field in rates]
    return "USD/1M tokens · " + " · ".join(parts)


def _listing_preview(session, provider, llm, details) -> tuple[str, ...]:
    if details is None:
        return ()
    source = catalog_status(session, provider, llm)["source"]
    entries = []
    if details.context_tokens is not None:
        entries.append(f"{details.context_tokens:,} context tokens")
    if details.output_tokens is not None:
        entries.append(f"{details.output_tokens:,} output tokens")
    if details.capabilities:
        entries.append(", ".join(details.capabilities))
    rows = [f"{source.capitalize()} · {' · '.join(entries)}"] if entries else []
    if pricing := _listing_rates(details):
        rows.append(f"{source.capitalize()} rates · {pricing}")
    return tuple(rows)


def model_preview(session, provider: str, model: str, *, draft_client=None) -> tuple[str, ...]:
    """Describe the model card for this route using local metadata only."""
    from wairu.repl.routing_status import route_health_warning

    if not MODEL_ID.fullmatch(model) or not model.isprintable():
        raise ValueError("Enter a model ID, for example team/chat-model.")
    llm = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    _, instance = _provider(llm, provider)
    card = _card(llm, instance, model)
    details = discovered_model_details(session, provider, llm).get(model)
    listing = _listing_preview(session, provider, llm, details)
    health = route_health_warning(session, f"{provider}:{model}", draft_client=draft_client)
    warning = (health,) if health else ()
    if card is None:
        description = "No model card"
        if details is None or not details.token_rates:
            description += (" · base rates unknown" if listing else " · token limits, capabilities and rates unknown")
        return (*listing, description, *warning)

    source = _CARD_LABELS.get(card.source, "model card")
    if card.context and card.context.max_input_tokens > 0:
        limits = f"{card.context.max_input_tokens:,} input tokens"
    else:
        limits = "input limit unknown"
    if card.context and card.context.max_output_tokens and card.context.max_output_tokens > 0:
        limits += f" · {card.context.max_output_tokens:,} output tokens"
    features = _model_capabilities(card)
    capabilities = f"Card lists {', '.join(features)}" if features else "Capabilities unknown"

    tariff = getattr(llm, "get_chat_tariff_card", None)
    pricing_card = tariff(instance, model) if tariff else card
    pricing = pricing_card.pricing if pricing_card is not None else None
    rates = pricing.per_million_tokens if pricing else None
    price = "Base token rates unknown"
    if rates is not None:
        currency = pricing.currency if re.fullmatch(r"[A-Z]{3}", pricing.currency) else "currency unspecified"
        price = f"Card base {currency}/1M tokens · {rates.input:g} in · {rates.output:g} out"
        if pricing.context_tiers:
            price += " · context tiers apply"
    return (f"{limits} · {source}", capabilities, price, *listing, *warning)


def route_candidates(
    session, provider: str | None = None, *, draft_client=None, configured=None, model_types=CHAT_TYPES,
    include_retired=False,
) -> list[str]:
    """Read configured providers or selectable model IDs in picker order."""
    if provider is not None:
        models, _ = _model_inventory(
            session, provider, draft_client=draft_client, configured=configured,
            model_types=model_types, include_retired=include_retired,
        )
        return list(models)

    from wairu.credentials import configured_providers

    llm = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    current_instances = set(llm.get_available_providers()) if llm is not None else set()
    inventory = configured_providers(session) if configured is None else configured
    current = current_route(session).provider
    return sorted(current_instances | inventory.keys(), key=lambda name: (name != current, name))


def _model_inventory(
    session, provider: str, *, draft_client=None, configured=None, model_types=CHAT_TYPES, include_retired=False,
    prefer_saved=False,
) -> tuple[dict[str, tuple[str, ...]], Callable[[str], Any]]:
    """Project selectable models and a lookup for their full local cards."""
    from wairu.credentials import configured_providers

    llm = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    current_instances = set(llm.get_available_providers()) if llm is not None else set()
    if provider not in current_instances:
        inventory = configured_providers(session) if configured is None else configured
        if provider not in inventory:
            raise ValueError("Unknown provider instance. Configure it in llmcore or select one with /provider.")
        entry = inventory[provider]
        adapter = entry.get("type") or provider
        if llm is not None and callable(getattr(llm, "list_model_cards", None)):
            list_cards = llm.list_model_cards
            lookup = llm.get_model_card
        else:
            from llmcore.model_cards import get_model_card_registry

            registry = get_model_card_registry()
            lookup = registry.get

            def list_cards(*, provider_name):
                return registry.list_cards(provider=provider_name)

        cards_by_id = {card.model_id: card for name in dict.fromkeys((adapter, provider))
                       for card in list_cards(provider_name=name)}
        cards = list(cards_by_id.values())
        default = entry.get("default_model")

        def find_card(model):
            return lookup(provider, model) or (lookup(adapter, model) if adapter != provider else None)
    else:
        _, instance = _provider(llm, provider)
        if listing := getattr(llm, "list_chat_model_cards", None):
            cards = listing(instance)
        else:
            cards = llm.list_model_cards(provider_name=instance.get_name())
        default = instance.default_model

        def find_card(model):
            return _card(llm, instance, model)

    models = {
        c.model_id: getattr(c, "source", None) for c in cards
        if c.model_type in model_types and (include_retired or getattr(c, "status", None) != "retired")
    }
    excluded = {c.model_id for c in cards if c.model_id not in models}
    current = current_route(session)
    active = current.model if current.provider == provider and current.model != "default" else None
    preferred = None
    if prefer_saved:
        from wairu.repl.startup_route import load_provider_model_preference

        scope = (provider_config_scope(llm, provider) if provider in current_instances
                 else session_provider_scope(session, provider))
        with suppress(ValueError):
            preferred = load_provider_model_preference(getattr(session, "config_path", None), provider, scope)
    defaults = list(dict.fromkeys(model for model in (preferred, active, default) if model and model not in excluded))
    listed = discovered_models(session, provider, llm) - excluded
    status = catalog_status(session, provider, llm)
    listing = status["source"] if status else None
    ordered = [*defaults, *sorted(listed.difference(defaults), key=str.casefold),
               *sorted(models.keys() - listed - set(defaults), key=str.casefold)]
    sources = {model: tuple(label for label in (
        "saved preference" if model == preferred else None,
        "current route" if model == active else None,
        "provider default" if model == default else None,
        listing if model in listed else None,
        _CARD_LABELS.get(models[model], "model card") if model in models else None,
    ) if label) for model in ordered}
    return sources, find_card


def model_catalog_rows(session, tokens: list[str]) -> list[str]:
    """Filter model IDs and explain where they came from without contacting a provider."""
    from wairu.credentials import provider_instance_name

    instance = provider_instance_name(tokens[0])
    if instance is None:
        raise ValueError("Use /provider list INSTANCE [QUERY].")
    models, find_card = _model_inventory(session, instance, prefer_saved=True)
    details = discovered_model_details(session, instance)
    matches = matching_model_capabilities(
        models, " ".join(tokens[1:]), lambda model: _catalog_capabilities(find_card(model), details.get(model)),
    )
    rows = [f"Models on {instance} · {len(matches)} of {len(models)}"]
    if status := catalog_status(session, instance):
        rows.append(format_catalog_status(status))
    for model in matches[:40]:
        row = f"{model} · {', '.join(models[model])}"
        if pricing := _listing_rates(details.get(model)):
            row += f" · listing rates · {pricing}"
        rows.append(row)
    if len(matches) > 40:
        rows.append("Showing the first 40. Add a search term or use /model pick to browse all models.")
    if not models:
        rows.append(f"Use /model {instance}:MODEL to enter an ID or /provider refresh {instance} to request a listing.")
    return rows


def model_capability_inventory(
    session, provider: str, *, draft_client=None, configured=None, card_only=False,
) -> dict[str, tuple[str, ...]]:
    models, find_card = _model_inventory(session, provider, draft_client=draft_client, configured=configured)
    details = {} if card_only else discovered_model_details(session, provider, draft_client)
    return {model: _catalog_capabilities(find_card(model), details.get(model)) for model in models}


def model_picker_options(
    session, provider: str, *, draft_client=None, card_only=False,
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """Return selectable IDs, local capabilities and labels in picker order."""
    models, find_card = _model_inventory(session, provider, draft_client=draft_client, prefer_saved=True)
    details = {} if card_only else discovered_model_details(session, provider, draft_client)
    return (
        {model: _catalog_capabilities(find_card(model), details.get(model)) for model in models},
        {model: f"{model} · {', '.join(sources)}" if sources else model for model, sources in models.items()},
    )


async def provider_choices(session, *, configured=None) -> list[ProviderChoice]:
    from wairu.credentials import CredentialError, configured_providers, credential_states, pending_gateway_changes

    active = getattr(getattr(session, "_llmcore", None), "config", None)
    if configured is None:
        configured = await asyncio.to_thread(configured_providers, session, config=active)
    states = await asyncio.to_thread(credential_states, session, config=active)
    pending = {}
    with suppress(CredentialError):
        pending = await asyncio.to_thread(pending_gateway_changes, session)
    candidates = route_candidates(session, configured=configured)
    choices = [
        ProviderChoice(name, states.get(name, "configured"), profile_pending=name in pending,
                       upstream_endpoint=configured.get(name, {}).get("upstream_endpoint"),
                       sdk_missing=session_provider_dependency_issue(session, name) is not None)
        for name in (*candidates, *sorted(pending.keys() - set(candidates)))
    ]
    return sorted(choices, key=lambda row: row.subdued)


async def _check_gateway_profile(session, provider, *, client=None) -> None:
    from wairu.credentials import CredentialError, pending_gateway_changes

    try:
        changes = await asyncio.to_thread(pending_gateway_changes, session, client=client, instance=provider)
    except CredentialError:
        return  # Preserve access to live routes if the profile is temporarily unreadable.
    if provider in changes:
        fields = ", ".join(changes[provider])
        raise ValueError(f"Provider {provider} has profile changes pending reload ({fields}). Use /reload, then select it.")


async def local_model_routes(session, *, card_only=False) -> dict[str, LocalModelRoute]:
    """List exact chat routes and credential states without preparing a provider."""
    from wairu.credentials import configured_providers

    active = getattr(getattr(session, "_llmcore", None), "config", None)
    configured = await asyncio.to_thread(configured_providers, session, config=active)
    providers = await provider_choices(session, configured=configured)

    def collect():
        rows = {}
        for provider in providers:
            if provider.profile_pending:
                continue
            models = model_capability_inventory(session, provider.name, configured=configured, card_only=card_only)
            rows.update({
                f"{provider.name}:{model}": LocalModelRoute(provider, capabilities)
                for model, capabilities in models.items() if MODEL_ID.fullmatch(model) and model.isprintable()
            })
        return rows

    return await asyncio.to_thread(collect)


def matching_local_routes(rows: dict[str, LocalModelRoute], query: str) -> list[str]:
    return matching_model_capabilities(rows, query, lambda model: rows[model].capabilities)


def matching_model_capabilities(
    models: Collection[str], query: str, capabilities: Callable[[str], Collection[str]],
) -> list[str]:
    terms = query.casefold().split()
    required = {term.removeprefix("has:") for term in terms if term.startswith("has:")}
    names = " ".join(term for term in terms if not term.startswith("has:"))
    return [
        model for model in matching_model_ids(models, names)
        if not required or required.issubset(capabilities(model))
    ]


async def ensure_provider_credential(session, name: str, *, detached=False) -> None:
    """Only enter the hidden credential workflow when the user selects this provider."""
    from wairu.credentials import credential_states, register_provider_credential

    if dependency := session_provider_dependency_issue(session, name):
        raise dependency
    active = getattr(getattr(session, "_llmcore", None), "config", None)
    source = (await asyncio.to_thread(credential_states, session, config=active, instances=(name,))).get(name)
    if detached and source == "session key":
        raise ValueError(f"Save this provider key with /auth save {name} before using it for a detached worker.")
    if source in NEEDS_PROVIDER_KEY:
        saved, message = await register_provider_credential(
            session, name, allow_session=not detached, active_config=active,
        )
        if not saved:
            entry = configured_credential_env(session, name) if message != "Credential setup cancelled." else None
            raise ValueError(message + (f" You can export {entry} and reopen Wairu." if entry else ""))


def configured_credential_env(session, name: str) -> str | None:
    from wairu.credentials import provider_credential_env

    return provider_credential_env(session, name)


async def prepare_provider_selection(session, provider: str, *, detached=False):
    """Load a catalog for a selected provider while the current route stays active."""
    from wairu.credentials import compatible_provider_needs_key, require_compatible_provider_key

    await _check_gateway_profile(session, provider)
    if provider not in route_candidates(session):
        raise ValueError("Unknown provider instance. Check /provider list.")
    await ensure_provider_credential(session, provider, detached=detached)
    llm = getattr(session, "_llmcore", None)
    if llm is None:
        return await _new_client(session, provider, None)
    if provider not in llm.get_available_providers() or compatible_provider_needs_key(llm.get_provider(provider)):
        await session._ensure_provider_ready(provider)
        if llm is not session._llmcore:
            raise ValueError("The active profile changed while loading the provider. Select the route again.")
    _, instance = _provider(llm, provider)
    require_compatible_provider_key(instance)
    return None


async def _new_client(session, provider, model):
    if provider not in route_candidates(session):
        raise ValueError("Unknown provider instance. Configure it in llmcore or select one with /provider.")
    try:
        return await session._build_route_client(provider, model)
    except Exception as exc:
        from wairu.provider_status import provider_startup_issue

        raise ValueError(await asyncio.to_thread(provider_startup_issue, session, provider, exc)) from None


async def close_provider_draft(session, client) -> None:
    if client is not None and getattr(session, "_llmcore", None) is not client:
        with suppress(Exception):
            await client.close()


def _effort_unavailable(session, instance=None, model=None) -> str | None:
    if getattr(session, "recorded_pool_name", None):
        return "This run uses a budget-admitted pool. Select effort on a direct route."
    if getattr(session, "_recorded_budget", None) and instance is not None:
        from wairu.sessions.spending import supports_budgeted_coding_effort

        if not supports_budgeted_coding_effort(instance, model):
            return "The selected route cannot run a budgeted reasoning effort."
    settings = getattr(session, "_wairu_config_section", None)
    if getattr(session, "_record_coding_turns", False) and settings is not None:
        compaction = settings("compaction")
        if compaction.get("reactive") and compaction.get("retry_target"):
            return "Explicit reasoning effort requires the original route throughout the turn."
    return None


def _adapter(instance) -> str:
    # Named provider instances need the adapter namespace for capability metadata.
    settings = getattr(instance, "config", None)
    if isinstance(settings, dict) and settings.get("type") in {"openai", "openrouter"}:
        return settings["type"]
    try:
        from llmcore.providers.base import adapter_name
    except ImportError:
        return instance.get_name()
    return adapter_name(instance)


def effort_choices(session, provider: str, model: str, *, draft_client=None) -> tuple[str, ...]:
    """Read canonical effort levels and narrow them with route-specific model metadata."""
    llm = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    if (llm is None or provider not in llm.get_available_providers()
            or _effort_unavailable(session, llm.get_provider(provider), model)):
        return ("default",)
    return model_effort_choices(llm, provider, model, advertised=discovered_efforts(session, provider, model, llm))


def worker_effort_choices(session, provider: str, model: str, *, draft_client=None) -> tuple[str, ...]:
    llm = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    if llm is None or provider not in llm.get_available_providers():
        return ("default",)
    return model_effort_choices(llm, provider, model, advertised=discovered_efforts(session, provider, model, llm))


async def check_selected_effort(session) -> bool:
    """Return whether the next prompt must use the provider-listed effort parameter."""
    effort = getattr(session, "reasoning_effort", None)
    if effort is None or not session.manual_route:
        return False
    provider, model = session.provider, session.model
    needs_catalog = session.listed_effort_required
    if needs_catalog and not has_current_catalog(session, provider):
        if session._llmcore is None:
            raise ValueError("Restore access to the selected provider with /auth to verify its saved effort.")
        [refresh] = await refresh_catalogs(session, provider)
        if refresh.problem:
            raise ValueError(f"Could not verify the saved effort. {refresh.problem}")
    levels = discovered_efforts(session, provider, model)
    if (needs_catalog or levels is not None) and (
        levels is None or effort not in effort_choices(session, provider, model)
    ):
        raise ValueError("The refreshed model catalog changed the available effort. Choose again with /effort.")
    if levels is not None:
        session.listed_effort_required = True
    return session.listed_effort_required


async def discover_selected_effort(session, llm, provider: str, model: str, effort: str | None) -> None:
    """Consult OpenRouter once when an explicit level needs a live catalog."""
    if effort not in EFFORTS or has_current_catalog(session, provider, llm):
        return
    _, instance = _provider(llm, provider)
    if not _supports_catalog_efforts(instance, model) or effort in model_effort_choices(llm, provider, model):
        return
    [listing] = await refresh_catalogs(session, provider, client=llm)
    if listing.problem:
        raise ValueError(listing.problem)


def _supports_catalog_efforts(instance, model: str) -> bool:
    return (native_openrouter_catalog_settings(instance) is not None
            and "reasoning_effort" in instance.get_supported_parameters(model))


def can_fetch_model_efforts(session, provider: str, model: str, *, draft_client=None, worker=False) -> bool:
    """Offer explicit listing fetches only when the exact adapter can use them."""
    llm = draft_client if draft_client is not None else getattr(session, "_llmcore", None)
    if llm is None or provider not in llm.get_available_providers():
        return False
    instance = llm.get_provider(provider)
    return (worker or not _effort_unavailable(session, instance, model)) and _supports_catalog_efforts(instance, model)


async def fetch_model_efforts(session, provider: str, model: str, *, draft_client=None) -> str:
    [listing] = await refresh_catalogs(session, provider, client=draft_client)
    if listing.problem or discovered_efforts(session, provider, model, draft_client):
        return str(listing)
    return "The provider listing supplied no explicit effort levels for this model."


def model_effort_choices(llm, provider: str, model: str, *, advertised=None) -> tuple[str, ...]:
    _, instance = _provider(llm, provider)
    return instance_effort_choices(instance, model, read_card=lambda: _card(llm, instance, model),
                                   advertised=advertised)


def instance_effort_choices(instance, model: str, *, read_card=None, advertised=None) -> tuple[str, ...]:
    describe = getattr(instance, "get_supported_parameters", None)
    if not callable(describe):
        return ("default",)
    parameters = describe(model)
    supported = parameters.get("effort")
    if not isinstance(supported, dict):
        return ("default",)
    levels = supported.get("enum", EFFORTS)
    if advertised is not None:
        verified = (value for value in advertised if value in levels) if "reasoning_effort" in parameters else ()
        return ("default", *verified)
    card = read_card() if read_card is not None else None
    if card is None or not card.capabilities.reasoning:
        return ("default",)
    adapter = _adapter(instance)
    if adapter == "kimi":
        if model.startswith("kimi-k3"):
            metadata = getattr(card, "provider_extension", None) or {}
            levels = ("none", *metadata.get("reasoning_efforts", ("low", "high", "max")))
        elif model.startswith(("kimi-k2.5", "kimi-k2.6")):
            levels = ("none", "high")
        else:
            return ("default",)
    elif adapter == "deepseek":
        deepseek = getattr(card, "provider_deepseek", None)
        thinking = getattr(deepseek, "thinking_mode", None) or {}
        if native := thinking.get("reasoning_efforts"):
            levels = tuple("none" if value == "non-think" else value for value in native)
    elif adapter == "anthropic":
        anthropic = getattr(card, "provider_anthropic", None)
        if native := getattr(anthropic, "effort_levels", None):
            can_disable = "disabled" in (getattr(anthropic, "thinking_types", None) or ())
            levels = (*native, *(["none"] if can_disable else []))
    return ("default", *(value for value in EFFORTS if value in levels))


def split_model_reference(reference: str, providers) -> tuple[str | None, str, str]:
    """Unqualified registry IDs may contain slash or colon characters."""
    from wairu.credentials import provider_instance_name

    for delimiter in (":", "/"):
        before, sep, after = reference.partition(delimiter)
        if sep and (name := provider_instance_name(before)) in providers:
            return name, delimiter, after
    return None, "", reference


def parse_model_reference(session, reference: str) -> tuple[str | None, str]:
    provider, _, model = split_model_reference(reference, route_candidates(session))
    return provider, model


def parse_launch_model(
    config_path, provider: str | None, model: str | None, *, load_dotenv_file: bool = True,
) -> tuple[str | None, str | None, bool]:
    """Resolve a configured instance prefix while preserving an adapter's slash IDs and tags."""
    from types import SimpleNamespace

    from wairu.credentials import CredentialError, configured_providers, provider_instance_name

    if model is None or (":" not in model and (provider is not None or "/" not in model)):
        return provider, model, False
    try:
        providers = configured_providers(
            SimpleNamespace(config_path=config_path), load_dotenv_file=load_dotenv_file, require_reader=True,
        )
    except (CredentialError, ImportError):
        raise ValueError(
            "Could not resolve the model prefix in the provider profile. Check the profile and your llmcore "
            "installation, or specify --provider INSTANCE and a model ID without a colon."
        ) from None
    instance, delimiter, reference = split_model_reference(model, providers)
    # An explicit provider makes a slash part of the adapter's model ID.
    if instance is None or (provider is not None and delimiter == "/"):
        return provider, model, False
    if provider is not None and provider_instance_name(provider) != instance:
        raise ValueError("--provider and --model select different provider instances.")
    if not MODEL_ID.fullmatch(reference):
        raise ValueError("Use --model INSTANCE:MODEL with a valid model ID.")
    return instance, reference, True


async def apply_route(session, *, provider: str | None = None, model: str | None = None,
                      effort: str | None = None, default_model: bool = False, draft_client=None,
                      saved_scope: str | None = None, saved_listed_effort: bool = False,
                      selection_source: str = "chat selection", before_save: Callable[[], None] | None = None) -> RouteChoice:
    """Validate all selection fields before mutating the session."""
    from wairu.credentials import compatible_provider_needs_key

    if getattr(session, "recorded_pool_name", None):
        raise ValueError("Start a new run to change the route of a guarded model pool.")
    previous = current_route(session)
    selected_provider, selected_model = provider is not None, model is not None
    if provider is None and previous.provider == "default":
        raise ValueError("Select a provider first with /provider or /model pick.")
    provider = previous.provider if provider is None else provider
    if not _INSTANCE.fullmatch(provider):
        raise ValueError("Invalid provider instance name.")
    llm = getattr(session, "_llmcore", None)
    if model is None and not default_model:
        if provider == previous.provider and previous.model != "default":
            model = previous.model
    if model is not None and not MODEL_ID.fullmatch(model):
        raise ValueError("Enter a valid model ID without spaces, query options or a fragment.")
    if effort not in (None, "default"):
        if reason := _effort_unavailable(session):
            raise ValueError(reason)
    if getattr(session, "_record_coding_turns", False) and await session._pending_recorded_turn():
        raise ValueError(
            "Settle the pending recorded turn before selecting a new route. "
            "Use /recovery route to review a model change for a restorable first prompt."
        )
    if saved_scope is not None:
        try:
            observed_scope = await asyncio.to_thread(session_provider_scope, session, provider)
        except Exception:
            raise ValueError("Could not check the saved provider configuration.") from None
        if observed_scope != saved_scope:
            raise ValueError("The saved provider configuration changed. Select the route and save it again.")
    bootstrapping = llm is None
    if bootstrapping:
        if draft_client is None:
            await ensure_provider_credential(session, provider)
            llm = await _new_client(session, provider, model)
        else:
            llm = draft_client
    elif provider not in llm.get_available_providers() or compatible_provider_needs_key(llm.get_provider(provider)):
        await prepare_provider_selection(session, provider)
    remember = getattr(type(session), "remember_route", None)
    previous_selection = None
    try:
        await _check_gateway_profile(session, provider, client=llm)
        if saved_scope is None and not default_model:
            if effort in EFFORTS:
                route = _validate_route(session, llm, previous, provider, model, "default")
                await discover_selected_effort(session, llm, route.provider, route.model, effort)
            choice = _validate_route(session, llm, previous, provider, model, effort)
        else:
            from wairu.repl.startup_route import validate_launch_route

            choice, saved_listed_effort = await validate_launch_route(
                session, llm, provider, model, effort, scope=saved_scope, listed_effort=saved_listed_effort,
            )
        if remember and not bootstrapping and choice != previous:
            from wairu.repl.startup_route import capture_route

            with suppress(ValueError):
                previous_selection = capture_route(session)
        if bootstrapping:
            await session._activate_route_client(llm, choice)
    except BaseException:
        if bootstrapping and draft_client is None:
            await close_provider_draft(session, llm)
        raise
    session.listed_effort_required = (
        choice.effort is not None and (
            saved_listed_effort or choice.effort in (discovered_efforts(session, choice.provider, choice.model, llm) or ())
            or (effort is None and choice == previous and getattr(session, "listed_effort_required", False))
        )
    )
    session.provider, session.model, session.reasoning_effort = choice.provider, choice.model, choice.effort
    session.manual_route = True
    if isinstance(sources := getattr(session, "route_sources", None), dict):
        if selected_provider:
            sources["provider"] = selection_source
        if selected_model:
            sources["model"] = selection_source
        elif default_model or choice.model != previous.model or choice.provider != previous.provider:
            sources["model"] = "provider default selection"
        if effort is not None:
            sources["effort"] = selection_source
        elif default_model and choice.effort is not None:
            sources["effort"] = "provider default selection"
        elif default_model or (choice.provider, choice.model) != (previous.provider, previous.model):
            sources.pop("effort", None)
    router = getattr(session, "_router", None)
    if router is not None:
        router.enabled = False
    if before_save is not None:
        before_save()
    if remember:
        await remember(session, choice, previous=previous_selection)
    return choice


def worker_route_text(session) -> str:
    grant = getattr(session, "worker_route", None)
    if grant is None:
        return "Default worker route · inherited routing"
    from wairu.sessions.swarm_routes import split_worker_route

    provider, model, effort = split_worker_route(grant)
    return f"Default worker route · {provider}:{model}" + (f" · effort {effort}" if effort else "")


async def apply_worker_route(session, provider: str | None, model: str | None, effort="default", *,
                             before_save: Callable[[], None] | None = None) -> RouteChoice | None:
    """Choose an independent worker route without switching the parent client."""
    from wairu.sessions.swarm_routes import worker_grant

    swarm = getattr(session, "_swarm", None)
    llm = getattr(session, "_llmcore", None)
    if getattr(session, "_record_coding_turns", False) and await session._pending_recorded_turn():
        raise ValueError("Settle the pending recorded turn before changing the worker default.")
    if provider is None and model is None:
        if before_save is not None:
            before_save()
        await session.remember_worker_route()
        return None
    if getattr(session, "active_engine", None) != "lite" or swarm is None or llm is None:
        raise ValueError("Select a working Lite parent route with /model before setting the worker default.")
    if provider is None or model is None or not _INSTANCE.fullmatch(provider) or not MODEL_ID.fullmatch(model):
        raise ValueError("Use /secondary-model INSTANCE:MODEL with a configured provider instance.")
    await prepare_provider_selection(session, provider)
    await discover_selected_effort(session, llm, provider, model, effort)
    route = detached_route_choice(session, provider, model, effort=effort)
    grant = worker_grant(route.provider, route.model, route.effort)
    pinned = await asyncio.to_thread(swarm.prepare_worker_default, grant)
    if before_save is not None:
        before_save()
    await session.remember_worker_route(route, pinned=pinned)
    return route


def _validate_route(session, llm, previous, provider, model, effort) -> RouteChoice:
    from wairu.credentials import require_compatible_provider_key

    _, instance = _provider(llm, provider)
    require_compatible_provider_key(instance)
    model = model if model is not None else instance.default_model
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        raise ValueError("This provider has no default text model. Enter a model ID with /model.")
    card = _card(llm, instance, model)
    if card is not None and card.model_type not in CHAT_TYPES:
        raise ValueError("Choose a chat or multimodal model.")
    retaining_effort = effort is None and (provider, model) == (previous.provider, previous.model)
    if effort is None:
        effort = previous.effort if retaining_effort else None
    elif effort == "default":
        effort = None
    if effort is not None:
        if reason := _effort_unavailable(session, instance, model):
            raise ValueError(reason)
        if (retaining_effort and getattr(session, "listed_effort_required", False)
                and not has_current_catalog(session, provider, llm)):
            route_request(llm, provider, model, effort, listed_effort=True)
            return RouteChoice(provider, model, effort)
        choices = effort_choices(session, provider, model, draft_client=llm)
        if effort not in choices:
            raise ValueError(f"Choose an effort offered for this model ({', '.join(choices)}).")
    return RouteChoice(provider, model, effort)


def detached_route_choice(session, provider: str, model: str, *, effort="default", draft_client=None) -> RouteChoice:
    """Check a worker's text model with the picker client and leave the chat route in place."""
    llm = draft_client if draft_client is not None else session._llmcore
    if llm is None or not MODEL_ID.fullmatch(model):
        raise ValueError("Choose a configured provider and a valid model ID.")
    route = RouteChoice(provider, model)
    route = _validate_route(session, llm, route, provider, model, "default")
    if effort == "default":
        return route
    choices = worker_effort_choices(session, provider, model, draft_client=llm)
    if effort not in choices:
        raise ValueError(f"Choose an effort supported by this worker model ({', '.join(choices)}).")
    return replace(route, effort=effort)


def provider_effort_options(instance, model: str, effort: str, *, listed_effort=False) -> dict[str, Any]:
    if effort not in EFFORTS:
        raise ValueError("Invalid recorded reasoning effort.")
    adapter = _adapter(instance)
    if listed_effort and (adapter != "openrouter" or "reasoning_effort" not in instance.get_supported_parameters(model)):
        raise ValueError("This provider adapter cannot send the recorded OpenRouter catalog effort.")
    # OpenRouter clamps the canonical option against its own cached listing.
    # A level chosen from a fresh Wairu catalog uses the native option.
    options: dict[str, Any] = {"reasoning_effort" if listed_effort else "effort": effort}
    if effort != "none" and adapter == "deepseek":
        options["thinking"] = {"type": "enabled"}
    return options


def route_request(llm, provider: str, model: str, effort: str | None = None, *, listed_effort=False) -> dict[str, Any]:
    """Pin the configured instance even when llmcore has its own routing graph."""
    from llmcore.routing import Target

    if not _INSTANCE.fullmatch(provider) or not MODEL_ID.fullmatch(model):
        raise ValueError("The selected route no longer has a valid provider and model ID.")
    if provider not in llm.get_available_providers():
        raise ValueError("The selected provider is unavailable. Choose another with /model.")
    options: dict[str, Any] = {"target": Target(provider, model, instance=provider).spec()}
    if effort is not None:
        options.update(provider_effort_options(llm.get_provider(provider), model, effort, listed_effort=listed_effort))
    return options


def model_picker_request(session, argument: str) -> tuple[str | None, str | None] | None:
    """Resolve picker shortcuts while leaving exact model IDs to the route parser."""
    from wairu.credentials import provider_instance_name

    parts = argument.split(maxsplit=1)
    if not parts:
        return None, None
    action, *rest = parts
    if action.casefold() == "find":
        return None, rest[0] if rest else ""
    if action.casefold() == "pick":
        if not rest:
            return None, None
        name, *query = rest[0].split(maxsplit=1)
        if provider := provider_instance_name(name):
            return provider, query[0] if query else None
        raise ValueError("Use /model pick [INSTANCE [QUERY]].")
    if not rest and action.endswith((":", "/")):
        provider = provider_instance_name(action[:-1])
        if provider is not None and provider in route_candidates(session):
            return provider, None
    return None


def matching_provider_labels(names: Collection[str], query: str, labels: dict[str, str]) -> list[str]:
    """Match case-insensitive words from the provider name or key status."""
    terms = query.casefold().split()
    return [
        name for name in names
        if all(term in f"{name} {labels.get(name, '')}".casefold() for term in terms)
    ]


def matching_route_references(rows: dict[str, LocalModelRoute], query: str) -> list[str]:
    """Match model references plus their provider key status, keeping capability filters."""
    terms = query.casefold().split()
    required = {term.removeprefix("has:") for term in terms if term.startswith("has:")}
    words = [term for term in terms if not term.startswith("has:")]
    return [
        reference for reference, row in rows.items()
        if required.issubset(row.capabilities)
        and all(term in f"{reference} {row.provider.credential_label}".casefold() for term in words)
    ]


def _ansi_prompt(prompt: Callable[..., Any]) -> Callable[[str], Any] | None:
    """Return the ANSI formatter when this prompt renders terminal escape codes."""
    owner = getattr(prompt, "__self__", None)
    try:
        from prompt_toolkit import PromptSession

        if isinstance(owner, PromptSession):
            from prompt_toolkit.formatted_text import ANSI

            return ANSI
    except (ImportError, TypeError):
        return None
    return None


def matching_model_ids(models, query: str) -> list[str]:
    terms = query.casefold().split()
    return [model for model in models if all(term in model.casefold() for term in terms)]


async def choose_route(session, prompt: Callable[[str], Awaitable[str]], *, provider_only: bool = False,
                       worker: bool = False, provider: str | None = None,
                       effort_model: str | None = None, model_query: str | None = None,
                       recent: bool = False, vision_required: bool = False, key_menu: bool = False) -> RouteChoice | None:
    """Select a route with a numbered picker on a prompt-toolkit terminal."""
    if not worker and not key_menu and getattr(session, "recorded_pool_name", None):
        raise ValueError("Start a new run to change the route of a guarded model pool.")
    async def choose(title: str, choices: Collection[str], *, labels=None, refresh=None, preview=None, notice="",
                     query="", match=matching_model_ids, subdued: Collection[str] = ()) -> str | None:
        ansi = _ansi_prompt(prompt)
        matches = match(choices, query)
        offset = 0
        while True:
            visible = matches[offset:offset + _PAGE]
            lines = [title]
            for n, row in enumerate(visible, 1):
                entry = f"  {n}. {labels[row] if labels else row}"
                # Gray out missing-key providers when the terminal renders styles,
                # and keep the numbered entry with its textual key label otherwise.
                lines.append(f"{_DIM}{entry}{_DIM_RESET}" if ansi is not None and row in subdued else entry)
            if len(matches) > _PAGE:
                lines.append(f"Showing {offset + 1}–{offset + len(visible)} of {len(matches)}"
                             " · :next / :prev page · Type part of a name to filter.")
            if refresh:
                lines.append("Type :refresh to fetch models or =MODEL to enter a custom ID.")
            if preview:
                lines.append("Type ?MODEL to preview its model card.")
            if notice:
                lines.append(notice)
            message = "\n".join([*lines, "Number or search, blank cancels > "])
            reply = (await prompt(ansi(message) if ansi is not None and _DIM in message else message)).strip()
            if not reply:
                return None
            if reply.isascii() and reply.isdecimal() and len(reply) < 10 and 1 <= int(reply) <= len(visible):
                return visible[int(reply) - 1]
            if reply == ":next":
                if offset + _PAGE < len(matches):
                    offset += _PAGE
                continue
            if reply == ":prev":
                offset = max(0, offset - _PAGE)
                continue
            if refresh and reply == ":refresh":
                choices, labels, notice = await refresh()
                matches = match(choices, query)
                offset = 0
                continue
            if refresh and reply.startswith("="):
                if MODEL_ID.fullmatch(model := reply[1:].strip()):
                    return model
                notice = "Enter =MODEL with a valid model ID and no spaces, query options or fragment."
                continue
            if preview and reply.startswith("?"):
                try:
                    notice = preview(reply[1:].strip())
                except ValueError as exc:
                    notice = str(exc)
                continue
            if reply in choices:
                return reply
            query = reply
            matches = match(choices, query)
            offset = 0

    async def manage_keys(instance):
        from rich.text import Text

        from wairu.credentials import CredentialError, apply_provider_key_action, provider_key_menu
        from wairu.repl.commands import console

        if instance is None:
            rows = await provider_choices(session)
            providers = {row.name: str(row) for row in rows}
            if not providers:
                raise ValueError("No provider instances are configured.")
            instance = await choose("Manage provider keys", providers, labels=providers,
                                    notice="Filter by name or key status, for example missing.",
                                    match=lambda names, query: matching_provider_labels(names, query, providers),
                                    subdued={row.name for row in rows if row.subdued})
        if instance is None:
            return
        try:
            menu = await asyncio.to_thread(provider_key_menu, session, instance)
            details = "\n".join((f"Provider keys · {menu.instance}", *menu.details()))
            actions = menu.actions()
            if not actions:
                console.print(Text(details))
                return
            action = await choose(details, actions, labels=actions, notice="Enter keys only at the hidden prompt.")
            if action == "remove":
                action = await choose(f"Remove keys for {menu.instance}?", ["remove"], labels={"remove": actions[action]},
                                      notice=f"Destination · {menu.binding.destination}")
            if action is not None:
                console.print(Text(await apply_provider_key_action(session, menu, action)))
        except CredentialError as exc:
            console.print(Text(str(exc)))

    draft_client = None
    try:
        if key_menu:
            await manage_keys(provider)
            return None
        if recent:
            from wairu.repl.startup_route import apply_named_route, recent_route_choices

            routes = {str(route.choice): route for route in await recent_route_choices(session)}
            if not routes:
                raise ValueError("No earlier route selected in this conversation.")
            choice = await choose("Recent routes in this conversation", routes)
            return await apply_named_route(session, routes[choice]) if choice is not None else None
        if (provider is None and model_query is not None) or vision_required:
            rows = await local_model_routes(session, card_only=vision_required)
            if vision_required:
                rows = {key: row for key, row in rows.items() if "vision" in row.capabilities}
                if not rows:
                    raise ValueError("No configured models have known vision support. Use /image clear to send without images.")
            if not rows:
                raise ValueError("No local models found. Use /model pick INSTANCE or /model INSTANCE:MODEL.")
            reference = await choose(
                "Choose a vision model for the draft" if vision_required else "Find a model across providers",
                rows, query=model_query or "", notice=f"Filter by {_CAPABILITY_FILTERS} or key status.",
                labels={key: f"{key} · {row.provider.credential_label}" for key, row in rows.items()},
                match=matching_route_references,
                subdued={key for key, row in rows.items() if row.provider.subdued},
            )
            if reference is None:
                return None
            provider, effort_model = rows[reference].provider.name, reference.split(":", 1)[1]
        if provider is None:
            rows = await provider_choices(session)
            providers = {row.name: str(row) for row in rows}
            notice = "Filter by name or key status, for example environment or missing."
            if not worker:
                providers[":add"] = "Add OpenAI-compatible endpoint (:add)"
                notice += " Type :add to configure an endpoint."
            if provider_only:
                providers[":keys"] = "Manage provider keys (:keys)"
                notice += " Type :keys to manage credentials."
            if not providers:
                raise ValueError("No provider instances are configured. Check llmcore configuration and /auth.")
            provider = await choose("Choose a worker provider" if worker else "Choose a provider", list(providers),
                                    labels=providers, notice=notice,
                                    match=lambda names, query: matching_provider_labels(names, query, providers),
                                    subdued={row.name for row in rows if row.subdued})
            if provider is None:
                return None
            if provider == ":keys":
                await manage_keys(None)
                return None
            if provider == ":add":
                from wairu.config.provider_setup import add_provider, prompt_provider_setup

                setup = await prompt_provider_setup()
                if setup is None:
                    return None
                await add_provider(session, setup)
                provider = setup.name
        if provider_only:
            return await apply_route(session, provider=provider, default_model=True)
        draft_client = await prepare_provider_selection(session, provider)

        def models():
            return model_picker_options(session, provider, draft_client=draft_client)

        async def refresh():
            result, = await refresh_catalogs(session, provider, client=draft_client)
            return (*models(), result.report())

        def preview(model):
            return "\n".join((f"{provider}:{model}", *model_preview(session, provider, model, draft_client=draft_client)))

        model = effort_model
        if model is None:
            choices, labels = models()
            status = catalog_status(session, provider, draft_client)
            notice = f"Filter by {_CAPABILITY_FILTERS}."
            if status:
                notice += f"\n{format_catalog_status(status)}"
            model = await choose(
                f"Choose a model on {provider}", choices, labels=labels, refresh=refresh,
                preview=preview, notice=notice, query=model_query or "",
                match=lambda rows, query: matching_model_capabilities(rows, query, rows.__getitem__),
            )
        if model is None:
            return None
        select_effort = worker_effort_choices if worker else effort_choices
        notice = ""
        while True:
            choices = list(select_effort(session, provider, model, draft_client=draft_client))
            labels = {value: value for value in choices}
            if choices == ["default"] and can_fetch_model_efforts(
                session, provider, model, draft_client=draft_client, worker=worker,
            ):
                choices.append(":refresh")
                labels[":refresh"] = "Fetch provider efforts (:refresh)"
            effort = "default"
            if effort_model is not None or len(choices) > 1 or notice:
                effort = await choose("Choose reasoning effort", choices, labels=labels,
                                      notice="\n".join(filter(None, (preview(model), notice))))
            if effort != ":refresh":
                break
            notice = await fetch_model_efforts(session, provider, model, draft_client=draft_client)
        if effort is None:
            return None
        if vision_required:
            from wairu.sessions.handoff_images import require_vision_route

            client = draft_client if draft_client is not None else session._llmcore
            require_vision_route(client, provider, model)
        if worker:
            return await apply_worker_route(session, provider, model, effort)
        return await apply_route(session, provider=provider, model=model, effort=effort, draft_client=draft_client)
    except (EOFError, KeyboardInterrupt):
        return None
    finally:
        await close_provider_draft(session, draft_client)
