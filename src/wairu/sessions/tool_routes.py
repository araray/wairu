"""Exact provider identity for auxiliary model calls made by Lite tools."""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass

_INSTANCE = re.compile(r"[\w.-]+")


@dataclass(frozen=True, slots=True)
class ToolRoute:
    instance: str
    model: str

    @classmethod
    def from_receipt(cls, receipt) -> ToolRoute | None:
        if not isinstance(receipt, dict) or receipt.keys() != {"instance", "model"}:
            return None
        from wairu.repl.model_catalog import MODEL_ID

        instance, model = receipt["instance"], receipt["model"]
        if (isinstance(instance, str) and _INSTANCE.fullmatch(instance)
                and isinstance(model, str) and MODEL_ID.fullmatch(model)):
            return cls(instance, model)
        return None

    @classmethod
    def observed(cls, service) -> ToolRoute | None:
        return cls.from_receipt({"instance": service.get("configured_instance"), "model": service.get("model")})

    def receipt(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _ProviderToolContext:
    route: ToolRoute | None
    guarded: bool


_active: ContextVar[_ProviderToolContext | None] = ContextVar("wairu_provider_tool_route", default=None)


@contextmanager
def provider_tool_scope(route: ToolRoute | None, *, guarded: bool = False):
    token = _active.set(_ProviderToolContext(route, guarded))
    try:
        yield
    finally:
        _active.reset(token)


def provider_tool_problem() -> str | None:
    selection = _active.get()
    if selection is not None:
        if selection.guarded:
            return "Auxiliary provider calls require their own admission in a budgeted turn"
        if selection.route is None:
            return "The configured provider and model for this tool request could not be confirmed"
    return None


def _current_route() -> ToolRoute | None:
    if problem := provider_tool_problem():
        raise ValueError(problem)
    selection = _active.get()
    return selection.route if selection is not None else None


def active_tool_provider(client):
    route = _current_route()
    if route is None:
        provider = client.get_provider(None)
        return provider, getattr(provider, "default_model", None)
    if route.instance not in client.get_available_providers():
        raise ValueError("The configured provider for this tool request is unavailable")
    return client.get_provider(route.instance), route.model


def tool_model_card(client, provider, model):
    if _active.get() is not None and callable(lookup := getattr(client, "get_chat_model_card", None)):
        return lookup(provider, model)
    return client.get_model_card(provider.get_name(), model)


def tool_chat_options(client) -> dict[str, str]:
    route = _current_route()
    if route is None:
        return {}
    from wairu.repl.route_picker import route_request

    return {"provider_name": route.instance, "model_name": route.model, **route_request(client, route.instance, route.model)}
