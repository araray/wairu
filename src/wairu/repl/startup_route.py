"""Startup and conversation route preferences in the local operator journal."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from wairu.config import get_user_config_path
from wairu.repl.model_catalog import (
    MODEL_ID,
    discovered_efforts,
    has_current_catalog,
    provider_config_scope,
    refresh_catalogs,
    session_provider_scope,
)
from wairu.repl.route_picker import (
    _INSTANCE,
    EFFORTS,
    RouteChoice,
    _effort_unavailable,
    _validate_route,
    apply_route,
    close_provider_draft,
    current_route,
    detached_route_choice,
    discover_selected_effort,
    effort_choices,
    prepare_provider_selection,
    route_request,
)
from wairu.sessions.journal import UninitializedJournal, default_journal

_CATEGORY = "startup-route"
_OWNER = "@wairu-operator"
_PARENT = "interactive-preferences"
_SESSION_CATEGORY = "session-route"
_WORKER_CATEGORY = "worker-route"
_NAMED_CATEGORY = "named-route"
_PROVIDER_CATEGORY = "provider-route"
_ROUTE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


@dataclass(frozen=True)
class StartupRoute:
    choice: RouteChoice
    scope: str
    listed_effort: bool = False


@dataclass(frozen=True)
class SessionRoute:
    selected: StartupRoute | None = None
    automatic: bool | None = None
    credential_destination: str | None = None


class SavedProviderConfigurationChanged(ValueError):
    """The provider settings differ from those bound to a saved route."""

    restore_detail = "The saved provider configuration changed. Restore the original provider settings before resuming."


def _stream(config_path):
    path = Path(config_path) if config_path is not None else get_user_config_path()
    return uuid5(NAMESPACE_URL, f"wairu:startup-route:{path.resolve()}").hex


def _latest(db, stream, workspace=_OWNER, parent=_PARENT, category=_CATEGORY):
    return db.execute("""SELECT s.tail,e.body FROM streams s
        JOIN events e ON e.stream=s.id AND e.seq=s.tail
        WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=?""",
        (stream, workspace, category, parent)).fetchone()


def read_startup_route(config_path: str | Path | None) -> StartupRoute | None:
    """Read the route selected for this profile without creating local state."""
    try:
        with default_journal().transaction() as db:
            row = _latest(db, _stream(config_path))
    except (FileNotFoundError, UninitializedJournal):
        return None
    if row is None or (body := json.loads(row["body"])) == {}:
        return None
    return _exact_route(body)


def _exact_route(body):
    choice = RouteChoice(**body["choice"])
    scope = body["scope"]
    listed_effort = body.get("listed_effort", False)
    if (not isinstance(choice.provider, str) or not _INSTANCE.fullmatch(choice.provider)
            or not isinstance(choice.model, str) or not MODEL_ID.fullmatch(choice.model)
            or (choice.effort is not None and choice.effort not in EFFORTS)
            or type(listed_effort) is not bool or (listed_effort and choice.effort is None)
            or not isinstance(scope, str) or len(scope) != 64):
        raise ValueError("Invalid saved startup route")
    return StartupRoute(choice, scope, listed_effort)


def read_route_record(body) -> StartupRoute:
    """Validate the complete route record used to admit a headless turn."""
    if not isinstance(body, dict) or set(body) != {"choice", "scope", "listed_effort"}:
        raise ValueError("Invalid saved headless route")
    try:
        route = _exact_route(body)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid saved headless route") from exc
    if not all(char in "0123456789abcdef" for char in route.scope):
        raise ValueError("Invalid saved headless route scope")
    return route


def _route_fields(selection):
    return {"choice": asdict(selection.choice), "scope": selection.scope}


def capture_route(session) -> StartupRoute:
    """Capture the current direct route and the provider it was selected for."""
    client = getattr(session, "_llmcore", None)
    router = getattr(session, "_router", None)
    if client is None or session.recorded_pool_name or (router is not None and router.enabled):
        raise ValueError("Select a direct route with /model before saving it.")
    route = current_route(session)
    model = session.model or (route.model if route.model != "default" else None)
    choice = _validate_route(session, client, route, route.provider, model, None)
    listed_effort = choice.effort is not None and (
        session.listed_effort_required or discovered_efforts(session, choice.provider, choice.model, client) is not None
    )
    if (scope := provider_config_scope(client, choice.provider)) is None:
        raise ValueError("Choose a configured provider instance before saving the route.")
    return StartupRoute(choice, scope, listed_effort)


def _write(config_path, selection):
    journal = default_journal()
    if selection is None and not journal.path.is_file():
        return
    body = _route_fields(selection) if selection is not None else {}
    if selection is not None and selection.listed_effort:
        body["listed_effort"] = True
    _write_route(journal, _stream(config_path), _OWNER, _PARENT, _CATEGORY, body)


def _write_route(journal, stream, workspace, parent, category, body, *, initial=None):
    with journal.write_receipts() as db:
        row = _latest(db, stream, workspace, parent, category)
        if (json.loads(row["body"]) if row is not None else {}) == body:
            return
        at = row["tail"] if row is not None else 0
        prefix = category.removesuffix("-route")
        entries = (initial, body) if row is None and initial is not None and initial != body else (body,)
        for entry in entries:
            journal.append_in_transaction(
                db, stream=stream, workspace=workspace, parent=parent, category=category,
                expected_tail=at, command=f"{prefix}:{at + 1}",
                kind=f"{prefix}.route_saved" if entry else f"{prefix}.route_cleared", body=entry,
            )
            at += 1


def _session_stream(config_path, workspace, parent, category=_SESSION_CATEGORY):
    return uuid5(NAMESPACE_URL, json.dumps([category, _stream(config_path), workspace, parent])).hex


def read_session_route(config_path, workspace, parent) -> SessionRoute | None:
    stream = _session_stream(config_path, workspace, parent)
    try:
        with default_journal().transaction() as db:
            row = _latest(db, stream, workspace, parent, _SESSION_CATEGORY)
    except (FileNotFoundError, UninitializedJournal):
        return None
    if row is None:
        return None
    return _decode_session_route(row["body"])


def _decode_session_route(encoded) -> SessionRoute:
    body = json.loads(encoded)
    if not isinstance(body, dict):
        raise ValueError("Invalid saved conversation route")
    if set(body) == {"automatic"} and type(body["automatic"]) is bool:
        return SessionRoute(automatic=body["automatic"])
    if set(body) == {"selected", "listed_effort"} and isinstance(body["selected"], dict):
        selected = body["selected"]
        route = _exact_route({**selected, "listed_effort": body["listed_effort"]})
        destination = selected.get("credential_destination")
        if destination is not None and (not isinstance(destination, str) or not re.fullmatch(r"[0-9a-f]{64}", destination)):
            raise ValueError("Invalid saved credential destination")
        return SessionRoute(selected=route, credential_destination=destination)
    raise ValueError("Invalid saved conversation route")


def read_recent_session_routes(config_path, workspace, parent, *, excluding=None) -> list[StartupRoute]:
    """Read recent explicit selections from this conversation in selection order."""
    stream = _session_stream(config_path, workspace, parent)
    routes = []
    seen = {excluding}
    try:
        with default_journal().transaction() as db:
            rows = db.execute("""
                SELECT e.body FROM streams s JOIN events e ON e.stream=s.id
                WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?
                    AND e.kind='session.route_saved' AND json_type(e.body, '$.selected')='object'
                ORDER BY e.seq DESC
            """, (stream, workspace, parent, _SESSION_CATEGORY))
            for row in rows:
                route = _decode_session_route(row["body"]).selected
                if route and route.choice not in seen:
                    routes.append(route)
                    seen.add(route.choice)
                    if len(routes) == 8:
                        break
    except (FileNotFoundError, UninitializedJournal):
        return []
    return routes


async def recent_route_choices(session) -> list[StartupRoute]:
    router = getattr(session, "_router", None)
    excluding = None if getattr(router, "enabled", False) else current_route(session)
    try:
        return await asyncio.to_thread(
            read_recent_session_routes, session.config_path, str(Path.cwd().resolve()), session.session_id,
            excluding=excluding,
        )
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError):
        raise ValueError("Could not read recent routes for this conversation.") from None


def write_session_route(config_path, workspace, parent, selection: SessionRoute, *, previous=None) -> None:
    def selected_fields(route):
        return {"selected": _route_fields(route), "listed_effort": route.listed_effort}

    route = selection.selected
    body = {"automatic": selection.automatic} if route is None else selected_fields(route)
    if route is not None and selection.credential_destination is not None:
        body["selected"]["credential_destination"] = selection.credential_destination
    _write_route(
        default_journal(), _session_stream(config_path, workspace, parent), workspace, parent, _SESSION_CATEGORY, body,
        initial=selected_fields(previous) if previous is not None else None,
    )


def read_worker_route(config_path, workspace, parent) -> StartupRoute | None:
    journal = default_journal()
    stream = _session_stream(config_path, workspace, parent, _WORKER_CATEGORY)
    try:
        with journal.transaction() as db:
            row = _latest(db, stream, workspace, parent, _WORKER_CATEGORY)
    except (FileNotFoundError, UninitializedJournal):
        return None
    body = json.loads(row["body"]) if row is not None else {}
    return read_route_record(body) if body != {} else None


def write_worker_route(config_path, workspace, parent, selection: StartupRoute | None) -> None:
    journal = default_journal()
    if selection is None and not journal.path.is_file():
        return
    stream = _session_stream(config_path, workspace, parent, _WORKER_CATEGORY)
    body = {**_route_fields(selection), "listed_effort": selection.listed_effort} if selection is not None else {}
    _write_route(journal, stream, workspace, parent, _WORKER_CATEGORY, body)


async def startup_route_command(session, tokens) -> str:
    action = tokens[0] if len(tokens) == 1 else "show" if not tokens else None
    try:
        if action == "show":
            selected = await asyncio.to_thread(read_startup_route, session.config_path)
            if selected is None:
                return "Startup route uses configuration. Use /model default save to save the current route."
            return f"Saved startup route · {selected.choice}"
        if action == "save":
            selection = capture_route(session)
            await asyncio.to_thread(_write, session.config_path, selection)
            return f"Saved startup route · {selection.choice}"
        if action == "clear":
            await asyncio.to_thread(_write, session.config_path, None)
            return "Cleared the saved startup route. Future launches use configuration."
    except (OSError, sqlite3.Error, TypeError, KeyError):
        raise ValueError("Could not access the saved startup route for this config profile.") from None
    raise ValueError("Use /model default [show|save|clear].")


def read_named_routes(config_path) -> dict[str, StartupRoute]:
    """Read the current named routes for this config profile."""
    try:
        with default_journal().transaction() as db:
            rows = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
                WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind='named.route_saved'""",
                (_OWNER, _stream(config_path), _NAMED_CATEGORY)).fetchall()
        saved = {}
        for row in rows:
            body = json.loads(row["body"])
            name = body.pop("name")
            if not isinstance(name, str) or not _ROUTE_NAME.fullmatch(name) or name in saved:
                raise ValueError("Invalid saved route name")
            saved[name] = read_route_record(body)
        return dict(sorted(saved.items()))
    except (FileNotFoundError, UninitializedJournal):
        return {}
    except (OSError, sqlite3.Error, AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("Could not read the named routes for this config profile.") from None


def read_named_launch_route(config_path, name: str, *, load_dotenv_file: bool = True) -> StartupRoute:
    """Resolve an explicit launch by name and check its destination before opening a client."""
    name = name.lower()
    if not _ROUTE_NAME.fullmatch(name):
        raise ValueError("Use --route NAME with a name from /model saved.")
    selection = read_named_routes(config_path).get(name)
    if selection is None:
        raise ValueError("No route saved under that name for this config profile. Use /model saved to list routes.")
    try:
        session = SimpleNamespace(config_path=config_path)
        if load_dotenv_file:
            scope = session_provider_scope(session, selection.choice.provider)
        else:
            from wairu.credentials import _load_provider_config

            config = _load_provider_config(session, load_dotenv_file=False)
            scope = provider_config_scope(SimpleNamespace(config=config), selection.choice.provider)
    except Exception:
        raise ValueError("Could not check the saved provider configuration.") from None
    if scope != selection.scope:
        raise ValueError("The saved provider configuration changed. Select the route and save it again.")
    return selection


def _write_named_route(config_path, name, selection):
    profile = _stream(config_path)
    stream = uuid5(NAMESPACE_URL, f"wairu:named-route:{profile}:{name}").hex
    body = {"name": name, **_route_fields(selection), "listed_effort": selection.listed_effort} if selection else {}
    _write_route(default_journal(), stream, _OWNER, profile, _NAMED_CATEGORY, body)


def _provider_stream(config_path, provider):
    profile = _stream(config_path)
    return profile, uuid5(NAMESPACE_URL, f"wairu:provider-route:{profile}:{provider}").hex


def _read_provider_default(config_path, provider) -> StartupRoute | None:
    profile, stream = _provider_stream(config_path, provider)
    try:
        with default_journal().transaction() as db:
            row = _latest(db, stream, _OWNER, profile, _PROVIDER_CATEGORY)
        if row is None or (body := json.loads(row["body"])) == {}:
            return None
        route = read_route_record(body)
        if route.choice.provider != provider:
            raise ValueError("Invalid provider default")
        return route
    except (FileNotFoundError, UninitializedJournal):
        return None
    except (OSError, sqlite3.Error, ValueError):
        raise ValueError("Could not read the saved provider default.") from None


async def preferred_provider_route(session, client, provider) -> StartupRoute | None:
    """Read the preference for this provider's configured destination."""
    scope = provider_config_scope(client, provider)
    return await asyncio.to_thread(_matching_provider_default, getattr(session, "config_path", None), provider, scope)


def _matching_provider_default(config_path, provider, scope) -> StartupRoute | None:
    if scope is None:
        return None
    saved = _read_provider_default(config_path, provider)
    return saved if saved is not None and saved.scope == scope else None


def load_provider_model_preference(config_path, provider, scope) -> str | None:
    saved = _matching_provider_default(config_path, provider, scope)
    return saved.choice.model if saved is not None else None


def _write_provider_default(config_path, provider, route):
    profile, stream = _provider_stream(config_path, provider)
    body = asdict(route) if route is not None else {}
    _write_route(default_journal(), stream, _OWNER, profile, _PROVIDER_CATEGORY, body)


async def provider_default_command(session, tokens) -> str:
    from wairu.credentials import configured_providers, provider_instance_name

    effort = None
    if len(tokens) == 4 and tokens[2] == "--effort" and tokens[1] != "--clear":
        effort = tokens[3].casefold()
        if effort not in ("default", *EFFORTS):
            raise ValueError(f"Choose an effort from default, {', '.join(EFFORTS)}.")
        tokens = tokens[:2]
    if len(tokens) > 2:
        raise ValueError("Use /provider default [INSTANCE [MODEL [--effort LEVEL] | --clear]].")
    provider = provider_instance_name(tokens[0] if tokens else current_route(session).provider)
    config_path = session.config_path
    configured = await asyncio.to_thread(configured_providers, session)
    if provider not in configured:
        raise ValueError("Choose a configured provider from /provider list.")
    if len(tokens) == 2 and tokens[1] == "--clear":
        route = None
    else:
        scope = await asyncio.to_thread(session_provider_scope, session, provider)
        if scope is None:
            raise ValueError("Could not identify this provider's destination.")
        if len(tokens) != 2:
            saved = await asyncio.to_thread(_read_provider_default, config_path, provider)
            if saved is not None and saved.scope == scope:
                return f"Preferred provider model · {saved.choice}"
            configured_default = configured[provider].get("default_model") or "adapter default"
            stale = " · Saved preference belongs to a different destination" if saved is not None else ""
            return f"Configured provider model · {provider}:{configured_default}{stale}"
        model = tokens[1]
        if not MODEL_ID.fullmatch(model) or not model.isprintable() or model.startswith("-"):
            raise ValueError("Enter the provider's exact chat model ID.")
        route = StartupRoute(RouteChoice(provider, model), scope)
        if effort in EFFORTS:
            draft = await prepare_provider_selection(session, provider)
            try:
                client = draft if draft is not None else session._llmcore
                listed = effort in (discovered_efforts(session, provider, model, client) or ())
                choice, listed = await validate_launch_route(
                    session, client, provider, model, effort, scope=scope, listed_effort=listed,
                )
                route = StartupRoute(choice, scope, listed)
            finally:
                await close_provider_draft(session, draft)
    try:
        await asyncio.to_thread(_write_provider_default, config_path, provider, route)
    except (OSError, sqlite3.Error):
        raise ValueError("Could not update the saved provider default.") from None
    if route is None:
        return f"Cleared the preferred model for {provider}."
    return f"Preferred provider model · {route.choice}"


async def apply_named_route(session, route: StartupRoute, *, before_save: Callable[[], None] | None = None) -> RouteChoice:
    choice = route.choice
    return await apply_route(session, provider=choice.provider, model=choice.model, effort=choice.effort or "default",
                             saved_scope=route.scope, saved_listed_effort=route.listed_effort,
                             selection_source="saved route selected in chat", before_save=before_save)


async def prepare_saved_worker_route(session, route: StartupRoute, *, detached=False, allow_listed_effort=False):
    """Prepare an exact saved route for a worker without selecting it in chat."""
    choice = route.choice
    expected = route.scope
    changed = "The saved provider configuration changed. Select the route in chat and save it again."
    if await asyncio.to_thread(session_provider_scope, session, choice.provider) != expected:
        raise ValueError(changed)
    draft = await prepare_provider_selection(session, choice.provider, detached=detached)
    try:
        client = draft if draft is not None else session._llmcore
        if provider_config_scope(client, choice.provider) != expected:
            raise ValueError(changed)
        if route.listed_effort and allow_listed_effort:
            await validate_launch_route(
                session, client, choice.provider, choice.model, choice.effort, scope=expected,
                listed_effort=True, verify_listed_effort=True,
            )
        else:
            detached_route_choice(session, choice.provider, choice.model, effort=choice.effort or "default",
                                  draft_client=client)
    except (Exception, asyncio.CancelledError):
        await close_provider_draft(session, draft)
        raise
    return draft


async def named_route_command(session, words) -> str:
    action, *arguments = words
    if action == "saved":
        if arguments:
            raise ValueError("Use /model saved to list named routes.")
        routes = await asyncio.to_thread(read_named_routes, session.config_path)
        return ("\n".join(f"{name} · {route.choice}" for name, route in routes.items())
                if routes else "No named routes. Select a model and use /model save NAME.")
    if action not in {"save", "use", "forget"} or len(arguments) != 1 or not _ROUTE_NAME.fullmatch(name := arguments[0]):
        raise ValueError("Use /model save|use|forget NAME. Start with a letter or digit and use up to 40 characters.")
    if action == "save":
        selection = capture_route(session)
    else:
        routes = await asyncio.to_thread(read_named_routes, session.config_path)
        if name not in routes:
            raise ValueError("No route saved under that name. Use /model saved to list routes.")
        if action == "use":
            return f"Route selected · {await apply_named_route(session, routes[name])}"
        selection = None
    try:
        await asyncio.to_thread(_write_named_route, session.config_path, name, selection)
    except (OSError, sqlite3.Error, TypeError, KeyError):
        raise ValueError("Could not update the named routes for this config profile.") from None
    return f"Saved route {name} · {selection.choice}" if selection else f"Forgot saved route {name}"


async def apply_startup_route(session, saved: StartupRoute) -> str | None:
    """Use a validated exact route, or return a diagnostic before the configured fallback."""
    route = saved.choice
    return await apply_exact_launch_route(
        session, route.provider, route.model, route.effort, scope=saved.scope, listed_effort=saved.listed_effort,
    )


async def validate_launch_route(
    session, client, provider: str, model: str | None, effort: str | None, *,
    scope: str | None = None, listed_effort: bool = False, verify_listed_effort: bool = False,
) -> tuple[RouteChoice, bool]:
    """Check a submitted route or revalidate the binding of a saved route."""
    if scope is not None and provider_config_scope(client, provider) != scope:
        raise SavedProviderConfigurationChanged(
            "The saved provider configuration changed. Select the route and save it again."
        )
    if model is None and scope is None and (preferred := await preferred_provider_route(session, client, provider)):
        model = preferred.choice.model
        if effort is None:
            effort, scope, listed_effort = preferred.choice.effort, preferred.scope, preferred.listed_effort
    previous = RouteChoice(provider, model or "default")
    route = _validate_route(session, client, previous, provider, model, "default")
    if effort in (None, "default"):
        return route, False
    model = route.model
    if reason := _effort_unavailable(session, client.get_provider(provider)):
        raise ValueError(reason)
    if scope is None:
        await discover_selected_effort(session, client, provider, model, effort)
        listed_effort = effort in effort_choices(session, provider, model, draft_client=client) and effort in (
            discovered_efforts(session, provider, model, client) or ()
        )
    if listed_effort:
        route_request(client, provider, model, effort, listed_effort=True)
        if verify_listed_effort:
            [result] = await refresh_catalogs(session, provider, client=client)
            if result.problem:
                raise ValueError(f"Could not verify the saved effort. {result.problem}")
        if verify_listed_effort or has_current_catalog(session, provider, client):
            if (effort not in (discovered_efforts(session, provider, model, client) or ())
                    or effort not in effort_choices(session, provider, model, draft_client=client)):
                raise ValueError("The provider catalog no longer offers that saved effort. Select the route and save it again.")
        return replace(route, effort=effort), True
    return _validate_route(session, client, previous, provider, model, effort), False


async def apply_exact_launch_route(
    session, provider: str, model: str | None, effort: str | None, *, scope=None, listed_effort=False,
) -> str | None:
    """Open and validate the exact launch route before publishing its client."""
    from wairu.credentials import CredentialError

    if effort not in (None, "default") and (reason := _effort_unavailable(session)):
        return reason
    try:
        client = await session._build_route_client(provider, model)
    except CredentialError as exc:
        return str(exc)
    except Exception as failure:
        from wairu.provider_status import provider_startup_issue

        return await asyncio.to_thread(provider_startup_issue, session, provider, failure)
    try:
        route, listed_effort = await validate_launch_route(
            session, client, provider, model, effort, scope=scope, listed_effort=listed_effort,
        )
        session.provider, session.model, session.reasoning_effort = route.provider, route.model, route.effort
        session.manual_route = True
        session.listed_effort_required = listed_effort
        session._explicit_model = True
        session._llmcore = client
    except ValueError as exc:
        return str(exc)
    except Exception:
        return "The selected route could not be validated with the configured provider."
    finally:
        if session._llmcore is not client:
            with suppress(Exception):
                await client.close()
    return None
