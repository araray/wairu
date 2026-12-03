"""Controller-local completions for provider, model and effort arguments."""

from __future__ import annotations

from shlex import split

from wairu.credentials import AUTH_DOTENV_FLAGS, AUTH_PROVIDER_OPERATIONS, configured_providers, provider_instance_name
from wairu.repl.model_catalog import MODEL_ID, catalog_status, discovered_models
from wairu.repl.route_picker import (
    current_route,
    effort_choices,
    route_candidates,
    split_model_reference,
    worker_effort_choices,
)

_ROUTE_COMMANDS = {"auth", "context", "effort", "login", "logout", "model", "provider", "secondary-model", "status"}
_MODEL_ACTIONS = {"auto", "default", "find", "forget", "pick", "reset-health", "save", "saved", "show", "use"}


def _model_token(value):
    return bool(value and value.isprintable() and MODEL_ID.fullmatch(value) and not any(c in value for c in "\"'\\"))


def _model_options(session, fragment, providers, configured, *, main):
    provider, delimiter, model_prefix = split_model_reference(fragment, providers)
    if provider is None and main:
        provider = current_route(session).provider
    if not delimiter:
        yield from ((f"{name}:", "Choose a model on this provider") for name in providers)
    if provider not in providers:
        return
    listed = discovered_models(session, provider)
    status = catalog_status(session, provider)
    listed_hint = "Saved provider model" if status and status["source"] == "saved listing" else "Provider-listed model"
    for model in route_candidates(session, provider, configured=configured):
        if not _model_token(model) or not model.casefold().startswith(model_prefix.casefold()):
            continue
        if delimiter:
            candidate = f"{provider}{delimiter}{model}"
        elif (model.casefold() in _MODEL_ACTIONS
              or split_model_reference(model, providers)[1]):
            candidate = f"{provider}:{model}"
        else:
            candidate = model
        yield candidate, listed_hint if model in listed else "Configured or bundled model"


def _model_flags(session, context, providers, configured, *, worker=False):
    route, *flags = context
    if route.casefold() in _MODEL_ACTIONS:
        return []
    provider, _, model = split_model_reference(route, providers)
    if provider is None and not worker:
        provider = current_route(session).provider
    if (provider not in providers or not _model_token(model)
            or model not in route_candidates(session, provider, configured=configured)):
        return []
    if not flags:
        return [("--effort", "Choose reasoning effort")]
    if flags == ["--effort"]:
        choices = worker_effort_choices if worker else effort_choices
        return [(level, "Reasoning effort") for level in choices(session, provider, model)]
    return []


def _provider_setup_options(context):
    from wairu.config.provider_setup import PROVIDER_PROTOCOLS, parse_provider_setup

    if len(context) < 4:
        return []
    flags = context[4:]
    wants_protocol = flags[-1:] == ["--protocol"]
    if flags[-1:] in (["--key-env"], ["--context"]):
        return []
    try:
        parse_provider_setup(context[1:-1] if wants_protocol else context[1:])
    except ValueError:
        return []
    if wants_protocol:
        return list(PROVIDER_PROTOCOLS.items())
    used = {flag.partition("=")[0] for flag in flags if flag.startswith("--")}
    auth_flags = {"--key-env", "--no-key"}
    return [(flag, hint) for flag, hint in (
        ("--protocol", "Choose the gateway's API protocol"),
        ("--key-env", "Use a named environment variable"),
        ("--no-key", "Use an endpoint without authentication"),
        ("--context", "Set the model's input window"),
    ) if flag not in used and (flag not in auth_flags or not auth_flags & used)]


def _provider_edit_options(session, context, providers, configured):
    from wairu.config.provider_setup import PROVIDER_PROTOCOLS, parse_provider_edit

    if len(context) == 1:
        return [(name, "OpenAI-compatible gateway") for name in providers
                if configured.get(name, {}).get("type") == "vllm"]
    instance = provider_instance_name(context[1])
    if instance not in providers:
        return []
    flags = context[2:]
    known = flags[:-1] if flags[-1:] in (["--model"], ["--protocol"]) else flags
    if known:
        try:
            parse_provider_edit([instance, *known])
        except ValueError:
            return []
    if flags[-1:] == ["--protocol"]:
        return list(PROVIDER_PROTOCOLS.items())
    if flags[-1:] == ["--model"]:
        return [(model, "Chat model") for model in route_candidates(session, instance, configured=configured)
                if _model_token(model) and not model.startswith("-")]
    if flags[-1:] in (["--url"], ["--key-env"], ["--context"]):
        return []
    available = {
        "--url": "Change the gateway address", "--model": "Change the default model",
        "--protocol": "Change the API protocol", "--key-env": "Use a named environment variable",
        "--prompt-key": "Use hidden key entry", "--no-key": "Use an endpoint without authentication",
        "--context": "Set the input window", "--clear-context": "Restore the default input window",
        "--apply": "Reopen this conversation with the edited gateway",
    }
    used = {word.partition("=")[0] for word in flags if word.startswith("--")}
    for group in ({"--key-env", "--prompt-key", "--no-key"}, {"--context", "--clear-context"}):
        if group & used:
            used.update(group)
    return [(flag, hint) for flag, hint in available.items() if flag not in used]


def _provider_check_options(session, context, fragment, providers, configured):
    from wairu.repl.provider_check import parse_provider_check, probe_effort_choices

    pending_effort = context[-1] == "--effort"
    try:
        reference, flags = parse_provider_check(context[1:-1] if pending_effort else context[1:])
    except ValueError:
        return []
    chat, tools, profile, effort = (flags[key] for key in ("chat", "tools", "profile", "effort"))
    if chat and tools:
        return []
    if pending_effort:
        if effort is not None or not (chat or tools):
            return []
        return [(level, "Reasoning effort for this probe")
                for level in probe_effort_choices(session, configured, reference, profile=profile)]

    options = []
    if reference is None:
        options = (list(_model_options(session, fragment, providers, configured, main=False)) if ":" in fragment
                   else [(name, "Configured provider") for name in providers])
    if not (chat or tools):
        options.extend((
            ("--chat", "Send a short, metered chat probe"),
            ("--tools", "Test a native tool call and result with bounded requests"),
        ))
    elif effort is None:
        options.append(("--effort", "Set the probe's reasoning effort"))
    if not profile:
        options.append(("--profile", "Probe settings from the on-disk profile"))
    return options


def _inventory(session):
    client = getattr(session, "_llmcore", None)
    configured = {
        **getattr(session, "_completion_providers", {}),
        **configured_providers(session, config=getattr(client, "config", None) or {}),
    }
    providers = [name for name in route_candidates(session, configured=configured) if provider_instance_name(name) == name]
    return client, configured, providers


def worker_route_completions(session, fragment):
    from wairu.sessions.swarm_routes import guarded_pool_names

    client, configured, providers = _inventory(session)
    route, sep, effort = fragment.partition("?effort=")
    if not sep:
        return [*_model_options(session, fragment, providers, configured, main=False), *(
            (f"pool:{name}", "Guarded provider pool · requires a budget") for name in guarded_pool_names(client)
            if f"pool:{name}".casefold().startswith(fragment.casefold())
        )]
    provider, _, model = split_model_reference(route, providers)
    if not provider or model not in route_candidates(session, provider, configured=configured):
        return []
    return [(f"{route}{sep}{level}", "Reasoning effort") for level in worker_effort_choices(session, provider, model)
            if level != "default" and level.startswith(effort.casefold())]


def route_argument_completions(session, command, suffix):
    """Use only public provider definitions and already-loaded model metadata."""
    if command not in _ROUTE_COMMANDS:
        return []
    stem, space, fragment = suffix.rpartition(" ")
    context = stem.split()
    if command == "auth":
        try:
            context = split(stem)
        except ValueError:
            return []
    if command == "context":
        if not context or context[-1] != "--route":
            return []
        args = iter(context[:-1])
        for flag in args:
            if flag == "--text":
                continue
            if flag != "--route" or next(args, "").startswith("--"):
                return []
    if len(context) == 1 and (command, context[0].casefold()) in {("status", "routes"), ("model", "reset-health")}:
        from wairu.repl.routing_status import route_health_completions

        return [(f"{stem}{space}{value}", hint)
                for value, hint in route_health_completions(session, observed_only=command == "model")
                if value.casefold().startswith(fragment.casefold())]
    if not callable(getattr(session, "get_session_info", None)):
        return []
    client, configured, providers = _inventory(session)
    loaded = set(client.get_available_providers()) if client is not None else set()
    if command == "context":
        options = _model_options(
            session, fragment, [name for name in providers if name in loaded], configured, main=False,
        )
    elif command == "provider" and context and context[0].casefold() == "add":
        options = _provider_setup_options(context)
    elif command == "provider" and context and context[0].casefold() == "edit":
        options = _provider_edit_options(session, context, providers, configured)
    elif command == "provider" and context and context[0].casefold() == "remove":
        if len(context) == 1:
            options = _provider_edit_options(session, context, providers, configured)
        else:
            options = [("--apply", "Reopen this conversation with the updated profile")] if len(context) == 2 else []
    elif command == "provider" and context and context[0].casefold() == "check":
        options = _provider_check_options(session, context, fragment, providers, configured)
    elif ((command in {"provider", "login", "logout"} and not context)
            or (command == "provider" and len(context) == 1
                and context[0].casefold() in {"changes", "credentials", "default", "list", "refresh"})
            or (command == "auth" and len(context) == 1 and context[0] in AUTH_PROVIDER_OPERATIONS)):
        reserved = ({"add", "changes", "check", "credentials", "default", "edit", "list", "pick", "refresh", "remove"}
                    if command == "provider" and not context else set())
        options = ((name, "Provider client loaded" if name in loaded else "Configured provider")
                   for name in providers if name not in reserved)
    elif (command == "auth" and len(context) in (2, 4) and context[0] in {"add", "session"}
          and provider_instance_name(context[1]) in providers):
        used = context[2::2]
        if any(flag not in AUTH_DOTENV_FLAGS for flag in used):
            return []
        options = [(flag, hint) for flag, hint in AUTH_DOTENV_FLAGS.items() if flag not in used]
    elif (command == "provider" and len(context) == 2 and context[0].casefold() == "default"
          and (instance := provider_instance_name(context[1])) in providers):
        options = [("--clear", "Restore the configured default"), *(
            (model, "Chat model") for model in route_candidates(session, instance, configured=configured)
            if _model_token(model) and not model.startswith("-")
        )]
    elif (command == "provider" and len(context) in (3, 4) and context[0].casefold() == "default"
          and (instance := provider_instance_name(context[1])) in providers
          and _model_token(context[2]) and not context[2].startswith("-")):
        if len(context) == 3:
            options = [("--effort", "Choose reasoning effort")]
        elif context[3] == "--effort":
            options = [(level, "Reasoning effort") for level in effort_choices(session, instance, context[2])]
        else:
            return []
    elif command in {"model", "secondary-model"} and not context:
        options = _model_options(session, fragment, providers, configured, main=command == "model")
    elif command == "model" and [word.casefold() for word in context] == ["pick"]:
        options = ((name, "Browse this provider's models") for name in providers)
    elif command == "model" and len(context) == 2 and context[0].casefold() == "endpoints":
        options = [("--endpoint", "Select one exact OpenRouter endpoint tag")]
    elif command == "model" and len(context) == 1 and context[0].casefold() in {"use", "forget"}:
        from wairu.repl.startup_route import read_named_routes

        try:
            routes = read_named_routes(session.config_path)
        except (AttributeError, ValueError):
            return []
        options = ((name, str(route.choice)) for name, route in routes.items())
    elif command in {"model", "secondary-model"} and len(context) in (1, 2):
        options = _model_flags(session, context, providers, configured, worker=command == "secondary-model")
    elif command == "effort" and not context:
        route = current_route(session)
        options = ((level, "Reasoning effort") for level in effort_choices(session, route.provider, route.model))
    elif command == "status" and len(context) == 1 and context[0].casefold() in {"attempts", "latency", "providers"}:
        options = [(name, "Configured provider") for name in providers]
        if context[0].casefold() in {"attempts", "latency"}:
            options.extend((("--limit", "Set the number of outcomes"), ("--darwin", "Read saved Darwin attempts")))
        if context[0].casefold() == "attempts":
            options.append(("--turn", "Read requests for one recorded turn"))
    elif command == "status" and len(context) == 3 and context[0].casefold() == "attempts" and context[1] == "--turn":
        options = [("--before", "Read older requests"), ("--limit", "Set the number of requests")]
    elif (command == "status" and len(context) == 2 and context[0].casefold() in {"attempts", "latency"}
          and provider_instance_name(context[1])):
        options = [("--limit", "Set the number of outcomes"), ("--darwin", "Read saved Darwin attempts")]
    else:
        return []
    return [(stem + space + value, hint) for value, hint in options if value.casefold().startswith(fragment.casefold())]
