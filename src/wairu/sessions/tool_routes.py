"""Exact provider identity for auxiliary model calls made by Lite tools."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

from wairu.sessions.provider_tool_usage import PROVIDER_TOOLS, provider_tool_sample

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
    observe_usage: Callable[[str, Any], None] | None


_active: ContextVar[_ProviderToolContext | None] = ContextVar("wairu_provider_tool_route", default=None)


@contextmanager
def provider_tool_scope(
    route: ToolRoute | None, *, guarded: bool = False, observe_usage: Callable[[str, Any], None] | None = None,
):
    token = _active.set(_ProviderToolContext(route, guarded, observe_usage))
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def capture_provider_tool_usage(tool: str):
    selection = _active.get()
    calls = []
    if tool not in PROVIDER_TOOLS or selection is None or selection.observe_usage is None:
        yield calls
        return
    observe = selection.observe_usage

    def capture(name, usage):
        observe(name, usage)
        if name == tool:
            fields, _ = provider_tool_sample(usage)
            calls.append(fields)

    with provider_tool_scope(selection.route, guarded=selection.guarded, observe_usage=capture):
        yield calls


def provider_tool_problem() -> str | None:
    selection = _active.get()
    if selection is not None:
        if selection.guarded:
            return "Auxiliary provider calls require their own admission in a budgeted turn"
        if selection.route is None:
            return "The configured provider and model for this tool request could not be confirmed"
    return None


def provider_tool_active() -> bool:
    return _active.get() is not None


def provider_tool_budgeted() -> bool:
    selection = _active.get()
    return selection is not None and selection.guarded


def current_tool_route() -> ToolRoute | None:
    """Return the admitted route for a tool making an unguarded model call."""
    if problem := provider_tool_problem():
        raise ValueError(problem)
    selection = _active.get()
    return selection.route if selection is not None else None


def active_tool_provider(client, *, configured_route: ToolRoute | None = None):
    turn_route = current_tool_route()
    route = configured_route or turn_route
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
    route = current_tool_route()
    if route is None:
        return {}
    from wairu.repl.route_picker import route_request

    return {"provider_name": route.instance, "model_name": route.model, **route_request(client, route.instance, route.model)}


def _supports_tool_chat(method, request) -> bool:
    if not callable(method):
        return False
    try:
        inspect.signature(method).bind(**request)
    except (TypeError, ValueError):
        return False
    return True


async def provider_tool_chat(
    client, message: str, *, tool: str, legacy_session_id: str | None = None, **kwargs,
):
    """Make one isolated chat request and report usage to its owning Lite turn."""
    request = {**kwargs, **tool_chat_options(client), "message": message, "save_session": False}
    selection = _active.get()
    observe = selection.observe_usage if selection is not None else None
    metered = getattr(client, "chat_with_usage", None) if observe else None
    if observe and _supports_tool_chat(metered, request):
        reply = await metered(**request)
        if isinstance(reply, tuple) and len(reply) == 2:
            text, usage = reply
            observe(tool, usage)
            return text
        # A reply may already represent a charge. Use its text when present.
        observe(tool, None)
        if isinstance(reply, str):
            return reply
        raise ValueError("The provider tool returned no usable chat reply")

    if legacy_session_id is not None:
        request["session_id"] = legacy_session_id
    text = await client.chat(**request)
    if observe:
        observe(tool, None)
    return text


def record_media_provider_call(tool: str, provider: str, result, *, configured_route: ToolRoute | None = None) -> None:
    """Record a completed media endpoint call whose units are provider-specific."""
    selection = _active.get()
    if selection is not None and selection.observe_usage is not None and selection.route is not None:
        route = configured_route or selection.route
        usage = getattr(result, "usage", None)
        selection.observe_usage(tool, SimpleNamespace(
            provider=provider, configured_instance=route.instance, model=getattr(result, "model", None),
            provider_usage={"version": 1, "prompt_tokens": getattr(usage, "input_tokens", None),
                            "completion_tokens": getattr(usage, "output_tokens", None)},
        ))
