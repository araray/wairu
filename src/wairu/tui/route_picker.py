"""AVUI operator controls for selecting a provider, model and effort."""

from __future__ import annotations

import asyncio
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.render import Attr, Style
from avui.widget import WidgetConfig
from avui.widgets import AgentComposer, AgentComposerConfig, Label, ListView, Stack

from wairu.repl.model_catalog import (
    catalog_status,
    discovered_models,
    format_catalog_status,
    refresh_catalogs,
)
from wairu.repl.route_picker import (
    apply_route,
    apply_worker_route,
    close_provider_draft,
    current_route,
    effort_choices,
    prepare_provider_selection,
    provider_choices,
    route_candidates,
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


class RoutePicker:
    def __init__(self, session, close, *, provider_only=False, worker=False, start_add=False):
        self.session = session
        self.close = close
        self.provider_only = provider_only
        self.worker = worker
        self.pending = None
        self.draft_client = None
        self.title = Label("")
        self.hint = Label("")
        self.list = _RouteMenu()
        self.search = AgentComposer(
            WidgetConfig("route-search", focusable=True, tab_index=2),
            AgentComposerConfig(persist_history=False),
        )
        self.root = Stack(self.title, self.list, self.hint, self.search, id="route-picker")
        if start_add:
            self.add_endpoint()
        else:
            self.providers()

    def _focus(self, widget):
        if widget.tree is not None:
            widget.tree.focus_manager.request_focus(widget, "route-picker")

    def _activate(self, callback):
        if self.pending is not None:
            return
        try:
            callback()
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def _menu(self, title, choices, *, search=None, back=None, subdued=()):
        entries = [*choices]
        if back:
            entries.append(("Back", back))
        entries.append(("Return to chat", partial(self.close, None)))
        self.title.set_text(title)
        self.list.clear_filter()
        self.list.actions = [partial(self._activate, callback) for _, callback in entries]
        self.list.model.replace_all([
            {"id": i, "label": label, "subdued": i in subdued} for i, (label, _) in enumerate(entries)
        ])
        self.list.move_cursor_edge(False)
        self.hint.set_text("↑↓ Choose · Enter selects · Esc cancels" + (
            " · Tab opens search or =MODEL" if search else ""
        ))
        self.search.set_text("")
        self.search.set_visibility(Visibility.VISIBLE if search else Visibility.HIDDEN)
        self.search.set_submission_handler(search)
        self.root.set_tracks([Length.cells(1), Length.fill(), Length.cells(1), Length.cells(3 if search else 0)])
        self._focus(self.list)

    def providers(self):
        self._menu("Loading configured providers…", [])
        self.pending = asyncio.create_task(self._show_providers())

    async def _show_providers(self):
        current = worker_route_text(self.session) if self.worker else current_route(self.session)
        target = "worker provider" if self.worker else "provider"
        try:
            await self.close_draft()
            rows = await provider_choices(self.session)
            choices = [(str(row), partial(self.select_provider, row.name)) for row in rows]
            if not self.worker:
                choices.append(("Add OpenAI-compatible endpoint", self.add_endpoint))
            subdued = {i for i, row in enumerate(rows) if row.needs_key or row.credential == "external setup"}
            self._menu(f"Choose a {target} · {current}" if choices else "No configured providers · Check /auth",
                       choices, subdued=subdued)
        except ValueError as exc:
            self.hint.set_text(str(exc))
        finally:
            self.pending = None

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
        self.pending = asyncio.create_task(self._save_endpoint(setup))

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
        finally:
            self.pending = None

    def select_provider(self, provider):
        if self.provider_only:
            self.apply(provider, None, "default")
            return
        self.hint.set_text("Preparing provider…")
        self.pending = asyncio.create_task(self._prepare_provider(provider))

    async def _prepare_provider(self, provider):
        try:
            self.draft_client = await prepare_provider_selection(self.session, provider)
            self.models(provider)
        except ValueError as exc:
            self.hint.set_text(str(exc))
        finally:
            self.pending = None

    def models(self, provider):
        self._show_models(provider, "")

    def _show_models(self, provider, query, notice=""):
        def search(text, done):
            value = text.strip()
            asyncio.get_running_loop().call_soon(self._model_query, provider, value)
            done(True, "")

        models = route_candidates(self.session, provider, draft_client=self.draft_client)
        listed = discovered_models(self.session, provider, self.draft_client)
        status = catalog_status(self.session, provider, self.draft_client)
        source = "listed by provider" if status is None else status["source"]
        choices = [(f"{model} · {source}" if model in listed else model,
                    partial(self.select_model, provider, model)) for model in models if query.casefold() in model.casefold()]
        count = len(choices)
        suffix = f" · {count} {'match' if count == 1 else 'matches'} for {query}" if query else ""
        choices.append(("Refresh from provider", partial(self.refresh, provider, query)))
        title = f"Choose a model on {provider}{suffix}"
        if status:
            title += f" · {format_catalog_status(status)}"
        elif not query:
            title += f" · {count} models"
        self._menu(title, choices, search=search, back=self.providers)
        self.hint.set_text(notice or "↑↓ Choose · Tab searches · :refresh fetches models · =MODEL enters an ID")

    def _model_query(self, provider, query):
        if query.startswith("="):
            self._activate(partial(self.select_model, provider, query[1:].strip()))
        elif query == ":refresh":
            self._activate(partial(self.refresh, provider, ""))
        else:
            self._show_models(provider, query)

    def refresh(self, provider, query):
        self.hint.set_text(f"Fetching models from {provider}…")
        self.pending = asyncio.create_task(self._refresh_models(provider, query))

    async def _refresh_models(self, provider, query):
        try:
            result, = await refresh_catalogs(self.session, provider, client=self.draft_client)
            self._show_models(provider, query, str(result))
        except ValueError as exc:
            self.hint.set_text(str(exc))
        finally:
            self.pending = None

    def select_model(self, provider, model):
        if self.worker:
            self.apply(provider, model, "default")
            return
        choices = effort_choices(self.session, provider, model, draft_client=self.draft_client)
        self._menu(
            f"{provider}:{model} · Choose effort",
            [(effort, partial(self.apply, provider, model, effort)) for effort in choices],
            back=partial(self.models, provider),
        )
        if choices == ("default",):
            self.hint.set_text("Enter selects provider default · Esc cancels")

    def apply(self, provider, model, effort):
        self.hint.set_text("Selecting route…")
        self.pending = asyncio.create_task(self._apply(provider, model, effort))

    async def _apply(self, provider, model, effort):
        try:
            if self.worker:
                route = await apply_worker_route(self.session, provider, model)
            else:
                route = await apply_route(
                    self.session, provider=provider, model=model, effort=effort, default_model=self.provider_only,
                    draft_client=self.draft_client,
                )
        except ValueError as exc:
            self.hint.set_text(str(exc))
        else:
            self.close(route)
        finally:
            self.pending = None

    async def close_draft(self):
        client, self.draft_client = self.draft_client, None
        await close_provider_draft(self.session, client)

    async def shutdown(self):
        if self.pending is not None:
            self.pending.cancel()
            await asyncio.gather(self.pending, return_exceptions=True)
        await self.close_draft()
