"""AVUI operator controls for selecting a provider, model and effort."""

from __future__ import annotations

import asyncio
import shlex
import sqlite3
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.render import Attr, Style
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, ListView, Stack, TextInput

from wairu.credentials import CredentialError, apply_provider_key_action, provider_key_menu
from wairu.host.job_access import plain_output
from wairu.repl.model_catalog import (
    MODEL_ID,
    catalog_status,
    format_catalog_status,
    last_catalog_refresh,
    native_openrouter_catalog_settings,
    refresh_catalogs,
)
from wairu.repl.route_picker import (
    apply_route,
    apply_worker_route,
    can_fetch_model_efforts,
    close_provider_draft,
    current_route,
    detached_route_choice,
    effort_choices,
    fetch_model_efforts,
    local_model_routes,
    matching_local_routes,
    matching_model_capabilities,
    model_picker_options,
    model_preview,
    prepare_provider_selection,
    provider_choices,
    worker_effort_choices,
    worker_route_text,
)


class _RouteMenu(ListView):
    def __init__(self):
        super().__init__(WidgetConfig("route-options", tab_index=1))
        self.actions = []

    def activate_cursor(self):
        index = self.cursor_key
        if type(index) is not int or not 0 <= index < len(self.actions):
            return False
        super().activate_cursor()
        self.actions[index]()
        return True

    def paint_content(self, painter):
        visible = self.visible_range
        top = self.content_rect.origin.y
        dimmed = {
            top + row - visible.first for row in range(visible.first, visible.end)
            if self.model.at(row).get("subdued") is True
        }
        # Route rows are displayed in model order. Keep AVUI's clipping,
        # scrolling and cursor styling while adding the credential state.
        super().paint_content(_DimRows(painter, dimmed) if dimmed else painter)


class _DimRows:
    def __init__(self, painter, rows):
        self.painter = painter
        self.rows = rows

    def fill(self, rect, style=None):
        self.painter.fill(rect, style)

    def write_text(self, point, text, style=None, policy=None):
        if point.y in self.rows:
            style = (style or Style()).merge(Style(attrs=Attr.DIM))
        self.painter.write_text(point, text, style, policy)


class _RouteSearch(TextInput):
    def __init__(self, route_list, submit):
        super().__init__(WidgetConfig("route-search", tab_index=2))
        self.route_list = route_list
        self.submit_query = submit
        self._navigation = None
        self.set_max_length(4096)

    def on_mount(self):
        super().on_mount()
        router = self.tree.router
        self._navigation = router, router.add_handler(self, "input.key.pressed", self._navigate, capture=True)

    def on_unmount(self):
        if self._navigation is not None:
            router, handler = self._navigation
            router.remove_handler(handler)
            self._navigation = None
        super().on_unmount()

    def _navigate(self, context):
        key = context.event.payload.get("key")
        if key in {"Up", "Down"}:
            self.route_list.move_cursor(-1 if key == "Up" else 1)
        elif key in {"PageUp", "PageDown"}:
            self.route_list.move_cursor_page(-1 if key == "PageUp" else 1)
        elif key in {"Home", "End"} and not self.value:
            self.route_list.move_cursor_edge(key == "End")
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def submit(self):
        return self.submit_query(self.value)


class RoutePicker:
    def __init__(self, session, close, *, provider_only=False, worker=False, start_add=False, provider=None,
                 assignment=False, route_group=None, effort_model=None, model_query=None, load_pools=None, preview_pool=None,
                 vision_required=False, draft=None, key_menu=False):
        self.session = session
        self._on_close = close
        self._closed = False
        self._saving = False
        self.provider_only = provider_only
        self.key_menu = key_menu
        self.key_return = None
        self.worker = worker
        self.assignment = assignment
        self.vision_required = vision_required
        self.draft = draft
        self.pools = ()
        self.load_pools, self.preview_pool = load_pools, preview_pool
        self.pending = None
        self.draft_client = None
        self.title = Label("")
        self.details = (Label(""), Label(""), Label(""), Label(""))
        self.hint = Label("")
        self.list = _RouteMenu()
        self.route_search = _RouteSearch(self.list, self._submit_search)
        self.route_search.value_property.add_observer(self._search_changed)
        self.provider_page = None
        self.model_page = None
        self.local_models_page = None
        self.matches = 0
        self.search = AgentComposer(
            WidgetConfig("route-entry", focusable=True, tab_index=3),
            AgentComposerConfig(persist_history=False),
        )
        self.root = Stack(self.title, *self.details, self.list, self.hint, self.search, self.route_search,
                          id="route-picker")
        if key_menu and provider is not None:
            self.show_keys(provider)
        elif start_add:
            self.add_endpoint()
        elif route_group:
            self.saved_routes(recent=route_group == "recent")
        elif vision_required or (provider is None and model_query is not None):
            self.find_models(model_query or "")
        elif effort_model is not None:
            self.select_model(provider, effort_model)
        elif provider is not None:
            self._menu(f"Opening models on {provider}…", [], back=self.providers)
            self.select_provider(provider, query=model_query or "")
        else:
            self.providers()

    def _focus(self, widget):
        if widget.tree is not None:
            widget.tree.focus_manager.request_focus(widget, "route-picker")

    def _activate(self, callback):
        if self._closed or self.pending is not None:
            return
        try:
            callback()
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def _options(self, choices, *, back=None, subdued=()):
        entries = [*choices]
        if back:
            entries.append(("Back", back))
        entries.append(("Return to assignments" if self.assignment else "Return to chat", self.cancel))
        self.list.clear_filter()
        self.list.actions = [partial(self._activate, callback) for _, callback in entries]
        self.list.model.replace_all([
            {"id": i, "label": label, "subdued": i in subdued} for i, (label, _) in enumerate(entries)
        ])
        self.list.move_cursor_edge(False)

    def _menu(self, title, choices, *, search=None, back=None, subdued=(), details=()):
        self.provider_page = self.model_page = self.local_models_page = None
        self.route_search.set_visibility(Visibility.HIDDEN)
        self.title.set_text(title)
        for i, label in enumerate(self.details):
            label.set_text(details[i] if i < len(details) else "")
        self._options(choices, back=back, subdued=subdued)
        self.hint.set_text("↑↓ Choose · Enter selects · Esc cancels" + (
            " · Tab opens input" if search else ""
        ))
        self.search.set_text("")
        self.search.set_visibility(Visibility.VISIBLE if search else Visibility.HIDDEN)
        self.search.set_submission_handler(search)
        self._set_tracks(len(details), 3 if search else 0, 0)
        self._focus(self.list)

    def _set_tracks(self, detail_rows, search_rows, filter_rows):
        self.root.set_tracks([
            Length.cells(1), *(Length.cells(1 if i < detail_rows else 0) for i in range(len(self.details))),
            Length.fill(), Length.cells(1), Length.cells(search_rows), Length.cells(filter_rows),
        ])

    def _start(self, action):
        if self._closed:
            action.close()
            return
        task = self.pending = asyncio.create_task(self._run_action(action))
        task.add_done_callback(partial(self._action_done, action))

    async def _run_action(self, action):
        try:
            await action
        finally:
            self._release_action(asyncio.current_task())

    def _action_done(self, action, task):
        # A task cancelled before its first step has not awaited the action.
        if task.cancelled():
            action.close()
        self._release_action(task)

    def _release_action(self, task):
        if self.pending is task:
            self.pending = None
            self._saving = False

    def _saving_selection(self):
        self._saving = True
        self.hint.set_text("Saving the selected route…")

    def cancel(self):
        """Cancel the pending action before scheduling the widget unmount."""
        if self._closed or self._saving:
            return
        self._closed = True
        if self.pending is not None:
            self.pending.cancel()
        asyncio.get_running_loop().call_soon(self._on_close, None)

    def _finish(self, route):
        if not self._closed:
            self._closed = True
            self._on_close(route)

    def providers(self):
        self._menu("Loading configured providers…", [])
        self._start(self._show_providers())

    async def _show_providers(self):
        current = worker_route_text(self.session) if self.worker else current_route(self.session)
        target = "worker provider" if self.worker or self.assignment else "provider"
        try:
            await self.close_draft()
            rows = await provider_choices(self.session)
            if self.load_pools is not None and not self.key_menu:
                self.pools = await asyncio.to_thread(self.load_pools)
            self._show_filter("Filter providers", "")
            self.provider_page = (f"Choose a {target} · {current}", rows)
            self._render_provider_matches("")
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def _render_provider_matches(self, query):
        title, rows = self.provider_page
        terms = query.casefold().split()
        visible = [row for row in rows if all(term in f"{row} {row.credential}".casefold() for term in terms)]
        if self.key_menu:
            self.matches = len(visible)
            self.title.set_text("Manage provider keys")
            self._options([(str(row), partial(self.show_keys, row.name)) for row in visible], back=self.route_providers)
            self.hint.set_text("Filter by name or key source · Enter manages keys · Esc returns to chat")
            return
        pools = [name for name in self.pools if all(term in f"pool:{name}".casefold() for term in terms)]
        routes = []
        if not self.worker and not self.provider_only and not self.vision_required:
            if not self.assignment and all(term in "recent routes" for term in terms):
                routes.append(("Recent routes", partial(self.saved_routes, recent=True)))
            if all(term in "saved routes" for term in terms):
                routes.append(("Saved routes", self.saved_routes))
        setup_label = "Add OpenAI-compatible endpoint"
        show_setup = not (self.worker or self.assignment) and all(term in setup_label.casefold() for term in terms)
        key_label = "Manage provider keys"
        show_keys = self.provider_only and all(term in key_label.casefold() for term in terms)
        self.matches = len(visible) + len(pools) + (len(routes) + show_setup + show_keys if terms else 0)
        choices = [(str(row), partial(self.select_provider, row.name)) for row in visible]
        choices.extend((f"pool:{name} · guarded provider pool", partial(self._select_pool, name)) for name in pools)
        subdued = {i for i, row in enumerate(visible) if row.subdued
                   or (self.assignment and row.credential == "session key")}
        if show_setup:
            choices.append((setup_label, self.add_endpoint))
        if show_keys:
            choices.append((key_label, self.key_providers))
        choices.extend(routes)
        if not (self.worker or self.assignment or self.provider_only):
            choices.append(("Find models across providers", self.find_models))
        if terms:
            kind = "option" if show_setup or show_keys else "route" if pools or routes else "provider"
            title = f"{self.matches} matching {kind}{'' if self.matches == 1 else 's'} · {title}"
        elif not choices:
            title = "No configured providers · Check /auth"
        self.title.set_text(title)
        self._options(choices, subdued=subdued)
        filters = "name, key status or pool" if self.pools else "name or key status"
        self.hint.set_text(f"Type to filter by {filters} · ↑↓ Choose · Enter selects · Esc cancels")

    def route_providers(self):
        self.key_menu = False
        self.providers()

    def key_providers(self):
        self.key_menu = True
        self.providers()

    def show_keys(self, provider, *, back=None):
        self.key_return = back or self.key_providers
        self._menu("Reading provider key status…", [], back=self.key_return)
        self._start(self._read_keys(provider))

    async def _read_keys(self, provider):
        try:
            self._key_actions(await asyncio.to_thread(provider_key_menu, self.session, provider))
        except (CredentialError, ValueError) as exc:
            self.hint.set_text(plain_output(str(exc)))

    def _key_actions(self, menu):
        choices = [
            (label, partial(self._confirm_key_removal, menu) if action == "remove"
             else partial(self._start_key_action, menu, action))
            for action, label in menu.actions().items()
        ]
        self._menu(f"Provider keys · {menu.instance}", choices, back=self.key_return, details=menu.details())
        if choices:
            self.hint.set_text("Enter keys only at the hidden prompt · Esc returns to chat")

    def _confirm_key_removal(self, menu):
        self._menu(f"Remove Wairu keys for {menu.instance}?",
                   [("Confirm removal", partial(self._start_key_action, menu, "remove"))],
                   back=partial(self._key_actions, menu), details=menu.details())

    def _start_key_action(self, menu, action):
        self._start(self._key_action(menu, action))

    async def _key_action(self, menu, action):
        try:
            message = await apply_provider_key_action(self.session, menu, action)
            updated = await asyncio.to_thread(provider_key_menu, self.session, menu.instance)
        except (CredentialError, ValueError) as exc:
            self._key_actions(menu)
            self.hint.set_text(plain_output(str(exc)))
        else:
            self._key_actions(updated)
            self.hint.set_text(plain_output(message))

    def _select_pool(self, name):
        self.hint.set_text("Reading local pool and budget…")
        self._start(self._show_pool(name))

    async def _show_pool(self, name):
        try:
            pool, budget, offers = await self.preview_pool(name)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            count = len(offers)
            details = [f"{count} {'candidate' if count == 1 else 'candidates'} · {budget}"]
            details.extend(plain_output(f"{route} · up to {ceiling} per attempt") for route, ceiling in offers[:2])
            if count > 2:
                details[-1] += f" · +{count - 2} more"
            self._menu(f"pool:{name} · Guarded provider pool",
                       [(f"Use pool:{name}", partial(self._finish, pool))], back=self.providers, details=details)

    def saved_routes(self, *, recent=False):
        title = "Recent routes" if recent else "Saved routes"
        self._menu(f"Loading {title.lower()}…", [], back=self.providers)
        self._start(self._show_saved_routes(title, recent=recent))

    async def _show_saved_routes(self, title, *, recent):
        from wairu.repl.startup_route import read_named_routes, recent_route_choices

        try:
            if recent:
                entries = [(str(route.choice), route) for route in await recent_route_choices(self.session)]
                empty = "No earlier route selected in this conversation"
            else:
                routes = await asyncio.to_thread(read_named_routes, self.session.config_path)
                entries = [(f"{name} · {route.choice}", route) for name, route in routes.items()]
                empty = "No saved routes · Use /model save NAME in chat"
            choices = [(label, partial(self.select_saved_route, route)) for label, route in entries]
            self._menu(title if choices else empty, choices, back=self.providers)
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def select_saved_route(self, saved):
        self.hint.set_text("Selecting saved route…")
        self._start(self._apply_saved_route(saved))

    async def _apply_saved_route(self, saved):
        from wairu.repl.startup_route import apply_named_route, prepare_saved_worker_route

        try:
            if self.assignment:
                await self.close_draft()
                self.draft_client = await prepare_saved_worker_route(
                    self.session, saved, detached=True, allow_listed_effort=True,
                )
                route = saved
            else:
                route = await apply_named_route(self.session, saved, before_save=self._saving_selection)
        except ValueError as exc:
            self.hint.set_text(str(exc))
        else:
            self._finish(route)

    def add_endpoint(self, values=()):
        from wairu.config.provider_setup import GUIDED_FIELDS, describe_provider_setup, guided_setup

        index = len(values)
        back = partial(self.add_endpoint, values[:-1]) if index else self.providers
        if index == len(GUIDED_FIELDS):
            setup = guided_setup(values)
            self._menu(f"Review · {describe_provider_setup(setup)}",
                       [("Save and select", partial(self.save_endpoint, setup))], back=back)
            return
        label, hint, read, choices = GUIDED_FIELDS[index]

        def submit(text, done):
            try:
                value = read(text.strip())
            except ValueError as exc:
                self.hint.set_text(str(exc))
                done(False, str(exc))
                return
            done(True, "")
            asyncio.get_running_loop().call_soon(self.add_endpoint, (*values, value))

        self._menu(f"Add endpoint · {label}",
                   [(name, partial(self.add_endpoint, (*values, read(raw)))) for name, raw in choices],
                   search=submit, back=back)
        self.hint.set_text(f"Tab to type · {hint}" if choices else f"Enter continues · {hint}")
        if not choices:
            self._focus(self.search)

    def save_endpoint(self, setup):
        self.hint.set_text("Saving endpoint…")
        self._start(self._save_endpoint(setup))

    async def _save_endpoint(self, setup):
        from wairu.config.provider_setup import add_provider

        try:
            await add_provider(self.session, setup)
        except ValueError as exc:
            self.hint.set_text(str(exc))
        else:
            self._menu(f"Added provider {setup.name}",
                       [(f"Select {setup.name}", partial(self.select_provider, setup.name))],
                       back=self.providers)
            if self.provider_only:
                await self._apply(setup.name, None, "default")
            else:
                await self._prepare_provider(setup.name)

    def select_provider(self, provider, *, query="", model=None, back=None):
        if self.provider_only:
            self.apply(provider, None, None)
            return
        self.hint.set_text("Preparing provider…")
        self._start(self._prepare_provider(provider, model, query=query, back=back))

    async def _prepare_provider(self, provider, model=None, *, query="", back=None):
        try:
            await self.close_draft()
            self.draft_client = await prepare_provider_selection(self.session, provider, detached=self.assignment)
            if model is None:
                self.models(provider, query)
            else:
                self.select_model(provider, model, back=back or partial(self.find_models, self.route_search.value))
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def models(self, provider, query=""):
        self._show_models(provider, query)

    def find_models(self, query=""):
        if self.vision_required and not query:
            query = "has:vision"
        self._menu("Reading local models…", [], back=self.providers)
        self._start(self._show_local_models(query))

    async def _show_local_models(self, query):
        try:
            await self.close_draft()
            rows = await local_model_routes(self.session, card_only=self.vision_required)
            self._show_filter("Filter provider or model", query)
            self.local_models_page = rows
            self._render_local_matches(query)
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def _render_local_matches(self, query):
        rows = self.local_models_page
        matches = matching_local_routes(rows, query)
        self.matches = len(matches)
        choices = []
        subdued = []
        for reference in matches:
            row = rows[reference].provider
            if row.needs_key or row.credential == "external setup":
                subdued.append(len(choices))
            _, _, model = reference.partition(":")
            choices.append((f"{reference} · {row.credential_label}", partial(self._open_local_model, row.name, model)))
        title = "Choose a vision model for the draft" if self.vision_required else "Find a model across providers"
        self.title.set_text(f"{title} · {self.matches} of {len(rows)} local routes")
        self._options(choices, back=self.providers, subdued=set(subdued))
        self.hint.set_text("Filter by name or has:vision · ↑↓ Choose · Enter selects · Esc cancels")

    def _open_local_model(self, provider, model):
        self.hint.set_text("Preparing provider…")
        self._start(self._prepare_provider(provider, model))

    def _show_models(self, provider, query, notice=""):
        models, labels = model_picker_options(
            self.session, provider, draft_client=self.draft_client, card_only=self.vision_required,
        )
        status = catalog_status(self.session, provider, self.draft_client)
        self._show_filter("Filter models", query)
        self.model_page = (provider, models, labels, status, last_catalog_refresh(self.session, provider, self.draft_client))
        self._render_model_matches(query, notice)

    def _show_filter(self, placeholder, query):
        self.provider_page = self.model_page = self.local_models_page = None
        self.route_search.set_placeholder(placeholder)
        self.route_search.set_value(query)
        self.search.set_visibility(Visibility.HIDDEN)
        self.route_search.set_visibility(Visibility.VISIBLE)
        self._set_tracks(0, 0, 1)
        self._focus(self.route_search)

    def _search_changed(self, _old, query):
        if self._closed or self.pending is not None:
            return
        if self.provider_page is not None:
            self._render_provider_matches(query)
        elif self.model_page is not None:
            self._render_model_matches(query)
        elif self.local_models_page is not None:
            self._render_local_matches(query)

    def _render_model_matches(self, query, notice=""):
        provider, models, labels, status, refresh = self.model_page
        query = query.strip()
        special = query.startswith("=") or query == ":refresh"
        matches = matching_model_capabilities(models, "" if special else query, models.__getitem__)
        choices = [(labels[model], partial(self.select_model, provider, model)) for model in matches]
        count = len(choices)
        self.matches = count
        suffix = f" · {count} {'match' if count == 1 else 'matches'} for {query}" if query and not special else ""
        choices.append(("Refresh from provider", partial(self.refresh, provider, query)))
        title = f"Choose a model on {provider}{suffix}"
        if status:
            title += f" · {format_catalog_status(status)}"
        elif not query:
            title += f" · {count} models"
        self.title.set_text(title)
        self._options(choices, back=self.providers)
        changes = refresh.changes(limit=1, show_overflow=False) if refresh else ()
        if refresh and refresh.note:
            changes = (*changes, f"At refresh · {refresh.note}")
        for index, label in enumerate(self.details):
            label.set_text(changes[index] if index < len(changes) else "")
        self._set_tracks(len(changes), 0, 1)
        self.hint.set_text(notice or "Filter by name or has:vision · ↑↓ Choose · :refresh lists · =MODEL enters an ID")

    def _submit_search(self, query):
        if self._closed or self.pending is not None:
            return False
        if self.provider_page is not None:
            if self.matches or not query.strip():
                return self.list.activate_cursor()
            kind = "routes" if self.pools else "providers"
            self.hint.set_text(f"No matching {kind} · Edit or clear the filter")
            return False
        if self.local_models_page is not None:
            if self.matches or not query.strip():
                return self.list.activate_cursor()
            self.hint.set_text("No matching local models · Edit or clear the filter")
            return False
        if self.model_page is None:
            return False
        provider = self.model_page[0]
        query = query.strip()
        if query.startswith("="):
            model = query[1:].strip()
            if not MODEL_ID.fullmatch(model):
                self.hint.set_text("Enter =MODEL with a valid model ID and no spaces, query options or fragment.")
                return False
            self._activate(partial(self.select_model, provider, model))
        elif query == ":refresh":
            self._activate(partial(self.refresh, provider, ""))
        elif self.matches:
            return self.list.activate_cursor()
        else:
            self.hint.set_text("No matching models · Edit the filter, use :refresh or enter =MODEL")
            return False
        return True

    def refresh(self, provider, query):
        self.hint.set_text(f"Fetching models from {provider}…")
        self._start(self._refresh_models(provider, query))

    async def _refresh_models(self, provider, query):
        try:
            result, = await refresh_catalogs(self.session, provider, client=self.draft_client)
            self._show_models(provider, query, str(result))
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def select_model(self, provider, model, *, back=None, notice=""):
        from wairu.repl.provider_check import allows_metered_probe

        worker = self.worker or self.assignment
        pick_effort = worker_effort_choices if worker else effort_choices
        choices = pick_effort(self.session, provider, model, draft_client=self.draft_client)
        can_fetch = choices == ("default",) and can_fetch_model_efforts(
            self.session, provider, model, draft_client=self.draft_client, worker=worker,
        )
        if worker and choices == ("default",) and not can_fetch and not notice:
            self.apply(provider, model, "default")
            return
        back = back or partial(self.models, provider, self.route_search.value)
        options = [(effort, partial(self.apply, provider, model, effort)) for effort in choices]
        if can_fetch:
            options.append(("Fetch provider efforts", partial(self.fetch_efforts, provider, model, back)))
        if self.draft and not worker and getattr(self.session, "_tool_dispatcher", None) is not None:
            options.append(("Preview draft context", partial(self.preview_context, provider, model)))
        client = self.draft_client or getattr(self.session, "_llmcore", None)
        if not worker and client is not None and provider in client.get_available_providers():
            if settings := native_openrouter_catalog_settings(client.get_provider(provider)):
                reopen = partial(self.select_model, provider, model, back=back)
                key_env = settings.get("api_key_env_var") or "OPENROUTER_API_KEY"
                options.append(("Create an OpenRouter endpoint profile",
                                partial(self.pick_openrouter_endpoint, model, key_env, reopen)))
        if not worker and allows_metered_probe(self.session):
            for label, tools in (("Test chat · one provider request", False),
                                 ("Test native tools · up to two provider requests", True)):
                options.append((label, partial(self.choose_probe_effort, provider, model, back, tools=tools)))
        self._menu(
            f"{provider}:{model} · Choose effort",
            options,
            back=back,
            details=model_preview(self.session, provider, model, draft_client=self.draft_client),
        )
        current = current_route(self.session)
        if not worker and (provider, model) == (current.provider, current.model) and current.effort in choices:
            self.list.move_cursor(choices.index(current.effort))
        if notice:
            self.hint.set_text(notice)
        elif choices == ("default",):
            self.hint.set_text("Enter selects provider default · Esc cancels")

    def pick_openrouter_endpoint(self, model, key_env, back):
        self._menu(f"Loading OpenRouter endpoints for {model}…", [], back=back)
        self._start(self._show_openrouter_endpoints(model, key_env, back))

    async def _show_openrouter_endpoints(self, model, key_env, back):
        from decimal import Decimal

        from wairu.repl.model_endpoints import openrouter_model_endpoints

        try:
            report = await openrouter_model_endpoints(model)
            choices = []
            for row in report["endpoints"]:
                rates = row["pricing"]
                price = f"${Decimal(rates['prompt']) * 1_000_000:g} in / ${Decimal(rates['completion']) * 1_000_000:g} out"
                label = f"{row['tag']} · {row['provider_name']} · {price} per 1M"
                choices.append((label, partial(self._name_openrouter_endpoint, model, row["tag"], key_env, back)))
            self._menu(f"OpenRouter endpoints for {model}" if choices else "No endpoints listed", choices, back=back)
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def _name_openrouter_endpoint(self, model, endpoint, default_env, back):
        def submit(text, done):
            try:
                fields = shlex.split(text)
                if len(fields) not in (1, 2):
                    raise ValueError("Enter a provider name and optionally a key variable name.")
            except ValueError as exc:
                done(False, str(exc))
                return
            name = fields[0].lower()
            key_env = fields[1] if len(fields) == 2 else default_env
            done(True, "")
            self.hint.set_text("Saving the provider profile…")
            self._start(self._save_openrouter_endpoint(name, model, endpoint, key_env, back))

        previous = partial(self.pick_openrouter_endpoint, model, default_env, back)
        self._menu(f"Create provider for {endpoint}", [], search=submit, back=previous)
        self.hint.set_text(f"Enter NAME [KEY_ENV] · default {default_env}")
        self._focus(self.search)

    async def _save_openrouter_endpoint(self, name, model, endpoint, key_env, back):
        from wairu.config.provider_setup import save_openrouter_endpoint

        try:
            await save_openrouter_endpoint(self.session.config_path, name, model, endpoint,
                                           key_env=key_env, session=self.session)
        except ValueError as exc:
            self.hint.set_text(str(exc))
        else:
            await self._prepare_provider(name, model, back=back)

    def choose_probe_effort(self, provider, model, back, *, tools):
        choices = effort_choices(self.session, provider, model, draft_client=self.draft_client)
        if choices == ("default",):
            self.probe_model(provider, model, back, effort="default", tools=tools)
            return
        label = "Test native tools" if tools else "Test chat"
        self._menu(
            f"{provider}:{model} · Choose effort to test",
            [(f"{label} · effort {effort}", partial(self.probe_model, provider, model, back, effort=effort, tools=tools))
             for effort in choices],
            back=partial(self.select_model, provider, model, back=back),
        )
        self.hint.set_text("Enter runs the probe · " + ("Up to two provider requests" if tools else "One provider request"))

    def probe_model(self, provider, model, back, *, effort, tools):
        self.hint.set_text(f"Testing {'native tool calling' if tools else 'chat'} on {provider}…")
        self._start(self._probe_model(provider, model, back, effort=effort, tools=tools))

    async def _probe_model(self, provider, model, back, *, effort, tools):
        from llmcore.exceptions import LLMCoreError

        from wairu.repl.provider_check import check_provider, format_provider_check

        try:
            report = await check_provider(self.session, f"{provider}:{model}", chat=not tools, tools=tools,
                                          effort=effort, draft_client=self.draft_client)
            lines = format_provider_check(report).splitlines()
            details = lines[1:3] + [f"Requested effort · {effort}", lines[-1]]
            choices = []
            if report["status"] in {"authentication_rejected", "missing_credentials"}:
                reload_model = partial(self.select_provider, provider, model=model, back=back)
                choices.append(("Manage provider keys", partial(self.show_keys, provider, back=reload_model)))
            elif report["status"] == "responded" and report["inference"] in {"text_received", "tool_feedback_verified"}:
                choices.append((f"Use tested route · effort {effort}", partial(self.apply, provider, model, effort)))
            self._menu(
                f"{provider}:{model} · {'Tool test' if tools else 'Chat test'}", choices,
                back=partial(self.select_model, provider, model, back=back),
                details=tuple(dict.fromkeys(plain_output(line) for line in details)),
            )
        except (LLMCoreError, OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)).split("\n", 1)[0])

    def fetch_efforts(self, provider, model, back):
        self.hint.set_text(f"Fetching supported efforts from {provider}…")
        self._start(self._fetch_efforts(provider, model, back))

    async def _fetch_efforts(self, provider, model, back):
        try:
            notice = await fetch_model_efforts(self.session, provider, model, draft_client=self.draft_client)
            self.select_model(provider, model, back=back, notice=notice)
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def preview_context(self, provider, model):
        self.hint.set_text("Preparing local context estimate…")
        self._start(self._preview_context(provider, model))

    async def _preview_context(self, provider, model):
        from llmcore.exceptions import LLMCoreError

        try:
            summary = await self.session.preview_draft_context(self.draft, routes=((provider, model),), compact=True)
        except (ValueError, OSError, sqlite3.Error, LLMCoreError) as exc:
            self.hint.set_text(plain_output(str(exc)).split("\n", 1)[0])
        else:
            self.hint.set_text(summary)

    def apply(self, provider, model, effort):
        self.hint.set_text("Selecting route…")
        self._start(self._apply(provider, model, effort))

    async def _apply(self, provider, model, effort):
        try:
            if self.assignment:
                route = detached_route_choice(self.session, provider, model, effort=effort, draft_client=self.draft_client)
            elif self.worker:
                route = await apply_worker_route(self.session, provider, model, effort, before_save=self._saving_selection)
            else:
                if self.vision_required:
                    from wairu.sessions.handoff_images import require_vision_route

                    client = self.draft_client if self.draft_client is not None else self.session._llmcore
                    require_vision_route(client, provider, model)
                route = await apply_route(
                    self.session, provider=provider, model=model, effort=effort, default_model=self.provider_only,
                    draft_client=self.draft_client, before_save=self._saving_selection,
                )
        except ValueError as exc:
            self.hint.set_text(str(exc))
        else:
            self._finish(route)

    async def close_draft(self):
        client, self.draft_client = self.draft_client, None
        await close_provider_draft(self.session, client)

    async def shutdown(self):
        pending = self.pending
        if pending is not None and not (self._saving or self._closed):
            pending.cancel()
        self._closed = True
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await self.close_draft()
