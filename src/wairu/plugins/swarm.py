"""Operator-enabled local review swarms for the lite tool dispatcher."""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from collections import Counter
from collections.abc import Awaitable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.swarm_control import member_stops, request_member_stop
from wairu.sessions.swarm_history import ParentHistory
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.swarm_routes import MemberRoute, split_route
from wairu.sessions.swarm_scheduling import RouteScheduler

if TYPE_CHECKING:
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.sessions.tool_dispatch import ToolDispatcher


MAX_MEMBERS = 128
GENERATION_SECONDS = 2 * 60 * 60
ITEM = "{{item}}"
_OMITTED = object()


def expand_swarm_prompts(description: str, prompt_template: str, items: list[str]) -> list[str]:
    """Validate the whole new-member batch before admitting its first worker."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a nonempty string")
    if not isinstance(prompt_template, str) or ITEM not in prompt_template:
        raise ValueError("prompt_template must contain {{item}}")
    if not isinstance(items, list) or not 2 <= len(items) <= MAX_MEMBERS:
        raise ValueError(f"items must contain 2 to {MAX_MEMBERS} entries")
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError("each item must be a nonempty string")
    prompts = [prompt_template.replace(ITEM, item) for item in items]
    if len({prompt.strip() for prompt in prompts}) != len(prompts):
        raise ValueError("expanded worker prompts must be distinct")
    return prompts


class LocalSwarm:
    """A dynamic ToolSource owned by a single interactive lite session."""

    name = "subagents"

    def __init__(
        self,
        dispatcher: ToolDispatcher,
        plugin: SubagentsPlugin,
        *,
        journal: SessionJournal | None = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.plugin = plugin
        self.journal = journal or default_journal()
        self._enabled_for: str | None = None
        self.allow_fork = False
        self.route_grants: tuple[str, ...] = ()
        self.budget_id: str | None = None
        self._history: ParentHistory | None = None
        self._history_error = "No completed parent history was captured for this turn"
        self._running = False
        self._active_batch: tuple[SwarmReceipts, str | None] | None = None
        self._tool = ToolDefinition(
            name="agent_swarm",
            description=(
                "Give independent code reviews to read-only workers. Send this call alone. "
                "Replace {{item}} in the shared prompt with each item. Results follow item order."
            ),
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "prompt_template", "items"],
                "properties": {
                    "description": {"type": "string", "minLength": 1},
                    "prompt_template": {"type": "string", "pattern": r"\{\{item\}\}"},
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": MAX_MEMBERS,
                        "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
            handler=self.run,
            requires_approval=True,
            risk_level="high",
            exclusive=True,
        )

    @property
    def enabled(self) -> bool:
        return self._enabled_for is not None and self._enabled_for == self.dispatcher.session_id

    def set_enabled(
        self, enabled: bool, *, allow_fork: bool = False, budget_id: str | None = None,
        routes: list[str] | None = None,
    ) -> None:
        if enabled and budget_id is not None:
            BudgetLedger(self.journal, str(Path.cwd().resolve())).status(budget_id)
        for grant in routes or []:
            split_route(grant)
        self.route_grants = tuple(dict.fromkeys(routes or [])) if enabled else ()
        self.budget_id = budget_id if enabled else None
        self._enabled_for = self.dispatcher.session_id if enabled else None
        self.allow_fork = enabled and allow_fork
        self._history = None
        properties = self._tool.parameters["properties"]
        if self.route_grants:
            choice = {"type": "string", "enum": list(self.route_grants)}
            properties["model"] = {**choice, "description": "Use this route for every fresh member."}
            properties["member_models"] = {
                "type": "array", "minItems": 2, "maxItems": MAX_MEMBERS, "items": choice,
                "description": "One granted route per item in input order. Use without model or fork.",
            }
        else:
            properties.pop("model", None)
            properties.pop("member_models", None)
        if self.allow_fork:
            properties["fork"] = {
                "type": "boolean",
                "description": "Give each worker a private copy of the completed conversation before this turn.",
            }
        else:
            properties.pop("fork", None)

    async def status_text(self) -> str:
        """Snapshot the active batch and workspace ledger without taking the coordinator lease."""
        if not self.enabled:
            return "Local swarm off."
        lines = ["Local swarm on."]
        if self.route_grants:
            lines.append("Granted routes: " + ", ".join(self.route_grants))
        if self.allow_fork:
            lines.append("Parent-history forks are enabled for this session.")
        budget_id = self.budget_id
        workspace = str(Path.cwd().resolve())
        if self._active_batch is not None:
            receipt, budget_id = self._active_batch
            workspace = receipt.workspace
            roster = await asyncio.to_thread(read_swarm, self.journal, workspace, receipt.id)
            counts = Counter(member["state"] for member in roster["members"])
            summary = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
            lines.append(f"Batch {receipt.id}, generation {roster['generation']}: {summary}.")
            pending = [
                m
                for m in roster["members"]
                if m["state"] in {"started", "stop_requested", "queued"}
            ]
            for member in pending[:5]:
                item = repr(member["item"])
                preview = item if len(item) <= 65 else item[:64] + "…"
                grant = member.get("requested_route", {}).get("grant")
                detail = f" · {grant}" if grant else ""
                lines.append(f"Member {member['ordinal']} · {member['state']}{detail} · {preview}")
            if len(pending) > 5:
                lines.append(
                    f"See all {len(pending)} pending members with wairu swarm status {receipt.id}."
                )
            for route in roster.get("routes", []):
                wait = max(0, math.ceil(route["blocked_until"] - time.time()))
                detail = f" · retry in {wait}s" if wait else ""
                waiting = route["queued_members"]
                if waiting:
                    detail += " · waiting members " + ", ".join(map(str, waiting[:5]))
                    if len(waiting) > 5:
                        detail += f" (+{len(waiting) - 5})"
                lines.append(
                    f"{route['provider']}/{route['model']} · {route['active']} active, "
                    f"{route['queued']} waiting · route limit {route['capacity']}{detail}"
                )
        if budget_id:
            balance = await asyncio.to_thread(
                BudgetLedger(self.journal, workspace).status, budget_id
            )
            lines.append(f"Budget {budget_id}")
            lines.append(
                f"{format_usd(balance['available'])} available · "
                f"{format_usd(balance['held'])} held · {format_usd(balance['settled'])} settled"
            )
            if balance["quote_breached"]:
                lines.append("New admissions frozen after a provider overrun.")
        return "\n".join(lines)

    def stop_active_member(self, ordinal: int) -> Awaitable[dict]:
        """Bind an operator action to the active batch and generation before yielding."""
        if self._active_batch is None:
            raise ValueError("No active swarm in this session")
        receipt, _ = self._active_batch
        return asyncio.to_thread(
            request_member_stop,
            self.journal,
            receipt.workspace,
            receipt.id,
            ordinal,
            receipt.generation,
        )

    async def prepare_parent_turn(self, provider: str | None, model: str | None) -> None:
        """Capture the cursor before the parent model can append the swarm request itself."""
        self._history = None
        if self.enabled and self.allow_fork:
            self.dispatcher.last_service = None
            try:
                self._history = await self.plugin.capture_parent_history(provider, model)
            except Exception as exc:
                self._history_error = f"Cannot fork this parent turn: {exc}"

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return [self._tool] if self.enabled else []

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name != self._tool.name:
            raise LookupError("Unknown swarm tool")
        return await self.run(**arguments)

    def _unavailable(self) -> str | None:
        if not self.enabled:
            return "Enable this session's swarm with /swarm on."
        if self._running:
            return "A swarm is already running in this session."
        return None

    def _resolve_routes(
        self, choices: list, budget_id: str | None, *, inherited: bool = False
    ) -> list[MemberRoute]:
        for grant in choices:
            if not isinstance(grant, str) or (not inherited and grant not in self.route_grants):
                raise ValueError(f"Swarm route is not granted: {grant!r}")
        limit = None
        if budget_id:
            limit = BudgetLedger(self.journal, str(Path.cwd().resolve())).status(budget_id)["output_token_limit"]
        resolved = {
            grant: self.plugin.preview_member_route(grant, limit) for grant in dict.fromkeys(choices)
        }
        return [resolved[grant] for grant in choices]

    async def run(
        self, description: str, prompt_template: str, items: list[str], fork: bool = False,
        model: object = _OMITTED, member_models: object = _OMITTED,
    ) -> dict[str, Any]:
        if reason := self._unavailable():
            return {"ok": False, "error": reason}
        try:
            prompts = expand_swarm_prompts(description, prompt_template, items)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if type(fork) is not bool:
            return {"ok": False, "error": "fork must be a boolean"}
        choices = []
        if model is not _OMITTED or member_models is not _OMITTED:
            if fork:
                return {"ok": False, "error": "Forked members inherit their parent route"}
            if model is not _OMITTED and member_models is not _OMITTED:
                return {"ok": False, "error": "Choose either model or member_models"}
            choices = [model] * len(items) if model is not _OMITTED else member_models
            if not isinstance(choices, list) or len(choices) != len(items):
                return {"ok": False, "error": "member_models requires one route per item"}
        if fork and not self.allow_fork:
            return {"ok": False, "error": "Enable parent history with /swarm on --fork"}
        if fork and (not self._history or self._history.session != self.dispatcher.session_id):
            return {"ok": False, "error": self._history_error}
        budget_id = self.budget_id
        self._running = True
        try:
            try:
                routes = []
                if fork and self.plugin.supports_pinned_forks():
                    service = self.dispatcher.last_service or {}
                    instance, model_id = service.get("configured_instance"), service.get("model")
                    if not instance or not model_id:
                        raise ValueError("Cannot fork without the parent call's configured serving instance")
                    routes = await asyncio.to_thread(
                        self._resolve_routes, [f"{instance}/{model_id}"] * len(items), budget_id,
                        inherited=True,
                    )
                    if routes[0].provider != service.get("provider") or routes[0].instance != instance:
                        raise ValueError("Parent route changed before fork admission")
                elif choices:
                    routes = await asyncio.to_thread(self._resolve_routes, choices, budget_id)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            receipt = SwarmReceipts(
                self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id
            )
            with receipt.claim():
                scoped, policy = await asyncio.to_thread(self.plugin.review_scope)
                schedule = self._can_schedule()
                history = None
                if fork:
                    try:
                        history = await self.plugin.freeze_parent_history(self._history, receipt.id)
                        if routes:
                            history.update(provider=routes[0].provider, model=routes[0].model, instance=routes[0].instance)
                    except Exception as exc:
                        return {"ok": False, "error": f"Cannot freeze parent history: {exc}"}
                deadline = time.time() + GENERATION_SECONDS
                controls = self._can_stop_members()
                await receipt.record(
                    "open",
                    "batch.opened",
                    {
                        "version": 2 if routes else 1,
                        **({"member_routes": [r.record() for r in routes]} if routes else {}),
                        "generation_deadline": deadline,
                        **({"member_control": 1} if controls else {}),
                        **({"route_schedule": 1} if schedule else {}),
                        "session_id": receipt.parent,
                        "description": description,
                        "items": items,
                        "prompt_template": prompt_template,
                        "policy": policy,
                        **({"budget_id": budget_id} if budget_id else {}),
                        **({"fork": history} if history else {}),
                    },
                )
                return await self._launch(
                    receipt,
                    description,
                    items,
                    prompts,
                    scoped,
                    list(range(1, len(items) + 1)),
                    history=history,
                    routes=routes,
                    deadline=deadline,
                    controls=controls,
                    schedule=schedule,
                    budget_id=budget_id,
                )
        finally:
            self._running = False

    async def resume(
        self, batch: str, *, retry_unknown: bool = False, members: list[int] | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        """Operator-only recovery. Finished members retain their original receipts."""
        if reason := self._unavailable():
            return {"ok": False, "error": reason}
        self._running = True
        try:
            receipt = SwarmReceipts(
                self.journal, str(Path.cwd().resolve()), self.dispatcher.session_id, batch
            )
            first = await asyncio.to_thread(
                self.journal.events, receipt.workspace, "swarm", receipt.id, limit=1
            )
            manifest = first[0]["body"]
            if manifest["session_id"] != receipt.parent:
                raise ValueError("Attach to the original parent session before resuming the batch")
            with receipt.claim():
                roster = await asyncio.to_thread(
                    read_swarm, self.journal, receipt.workspace, receipt.id
                )
                if generation is not None and (type(generation) is not int or generation != roster["generation"]):
                    raise ValueError(f"Stale generation {generation}. This swarm is on generation {roster['generation']}")
                scoped, policy = await asyncio.to_thread(self.plugin.review_scope)
                if manifest.get("policy") != policy:
                    raise ValueError(
                        "The original reader, route or budget policy differs from this session"
                    )
                schedule = manifest.get("route_schedule")
                if schedule is not None and (schedule != 1 or not self._can_schedule()):
                    raise ValueError(
                        "This batch requires supported llmcore request scheduling to resume"
                    )
                budget_id = manifest.get("budget_id")
                if self.budget_id is not None and self.budget_id != budget_id:
                    raise ValueError("This batch was admitted under a different budget")
                if budget_id is not None:
                    ledger = BudgetLedger(self.journal, receipt.workspace)
                    await asyncio.to_thread(ledger.status, budget_id)
                if manifest.get("fork") and not self.allow_fork:
                    raise ValueError("Enable /swarm on --fork to reuse this batch's parent history")
                eligible = {"failed", "queued"} | ({"started"} if retry_unknown else set())
                selected = [m for m in roster["members"] if m["state"] in eligible]
                if members is not None:
                    if (
                        not isinstance(members, list) or not members
                        or any(type(n) is not int or n < 1 for n in members)
                        or len(set(members)) != len(members)
                    ):
                        raise ValueError("Select each positive member ordinal at most once")
                    requested = set(members)
                    ineligible = requested.difference(m["ordinal"] for m in selected)
                    if ineligible:
                        raise ValueError(f"Ineligible swarm members: {sorted(ineligible)}. Inspect the roster before retrying.")
                    selected = [m for m in selected if m["ordinal"] in requested]
                if not selected:
                    raise ValueError(
                        "No eligible members. Inspect the roster for unconfirmed attempts."
                    )
                prior_stops = any(
                    m["state"] in {"stop_requested", "stop_unconfirmed", "cancelled"}
                    for m in roster["members"]
                )
                ordinals = [m["ordinal"] for m in selected]
                pending = [
                    m for m in roster["members"]
                    if m["ordinal"] not in ordinals and m["state"] in {"started", "queued", "failed"}
                ]
                has_unknown = any(m["state"] == "started" for m in pending)
                routes = []
                if manifest["version"] == 2:
                    expected = [MemberRoute(**m["requested_route"]) for m in selected]
                    routes = await asyncio.to_thread(
                        self._resolve_routes, [r.grant for r in expected], budget_id,
                        inherited=bool(manifest.get("fork")),
                    )
                    if any(
                        r.provider != old.provider or (old.instance and old.instance != r.instance)
                        for r, old in zip(routes, expected, strict=True)
                    ):
                        raise ValueError("The original configured route now resolves to a different provider")
                items = [m["item"] for m in selected]
                prompts = [manifest["prompt_template"].replace(ITEM, item) for item in items]
                receipt.tail = roster["through_seq"]
                receipt.generation = roster["generation"] + 1
                deadline = time.time() + GENERATION_SECONDS
                controls = self._can_stop_members()
                version = roster.get("member_control")
                if version is not None and (version != 1 or not controls):
                    raise ValueError("This batch requires selected-member stop support to resume")
                await receipt.record(
                    "resume",
                    "batch.resumed",
                    {
                        "ordinals": ordinals,
                        "retry_unknown": retry_unknown,
                        "generation_deadline": deadline,
                        **({"member_control": 1} if controls else {}),
                    },
                )
                return await self._launch(
                    receipt,
                    manifest["description"],
                    items,
                    prompts,
                    scoped,
                    ordinals,
                    has_unknown=has_unknown,
                    remaining_members=[m["ordinal"] for m in pending],
                    prior_stops=prior_stops,
                    deadline=deadline,
                    controls=controls,
                    history=manifest.get("fork"),
                    routes=routes,
                    schedule=schedule == 1,
                    budget_id=budget_id,
                )
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self._running = False

    def _can_stop_members(self) -> bool:
        return "requested_stops" in inspect.signature(self.plugin.review_items).parameters

    def _can_schedule(self) -> bool:
        check = getattr(self.plugin, "supports_request_scheduling", None)
        return callable(check) and check() is True

    async def _launch(
        self,
        receipt: SwarmReceipts,
        description: str,
        items: list[str],
        prompts: list[str],
        scoped: list,
        ordinals: list[int],
        *,
        deadline: float,
        controls: bool,
        prior_stops: bool = False,
        has_unknown: bool = False,
        remaining_members: list[int] | None = None,
        routes: list[MemberRoute] | None = None,
        schedule: bool = False,
        history: dict[str, Any] | None = None,
        budget_id: str | None = None,
    ) -> dict[str, Any]:
        state = "failed"
        self._active_batch = (receipt, budget_id)

        async def member_event(position, result):
            await receipt.member_event(ordinals[position - 1], result)

        async def requested_stops() -> set[int]:
            requests = await asyncio.to_thread(
                member_stops, self.journal, receipt.workspace, receipt.id
            )
            # Older accepted stops also fence automatic resume if the operator
            # races the successor between roster inspection and generation commit.
            stopped = {member for (gen, member) in requests if gen <= receipt.generation}
            return {i for i, member in enumerate(ordinals, 1) if member in stopped}

        try:
            schedules = None
            if schedule:
                scheduler = RouteScheduler(self.journal, receipt.workspace)
                await asyncio.to_thread(scheduler.start_generation, receipt.id, receipt.generation)
                schedules = [
                    scheduler.bind(receipt.id, receipt.generation, ordinal, deadline)
                    for ordinal in ordinals
                ]
            guards = None
            if budget_id:
                ledger = BudgetLedger(self.journal, receipt.workspace)
                guards = [
                    await asyncio.to_thread(
                        ledger.bind,
                        budget_id,
                        f"swarm/{receipt.id}/generation/{receipt.generation}/member/{ordinal}",
                    )
                    for ordinal in ordinals
                ]
            result = await asyncio.wait_for(
                self.plugin.review_items(
                    description,
                    items,
                    prompts,
                    observe_member=member_event,
                    **({"requested_stops": requested_stops} if controls else {}),
                    scoped=scoped,
                    **({"request_schedules": schedules} if schedules else {}),
                    **({"member_routes": routes} if routes else {}),
                    **({"spend_guards": guards} if guards else {}),
                    **({"history": history} if history else {}),
                ),
                timeout=max(0, deadline - time.time()),
            )
            if prior_stops:
                result["ok"] = False
                result["prior_member_stops"] = True
            if remaining_members:
                result["ok"] = False
                result["remaining_members"] = remaining_members
            if has_unknown:
                result["ok"] = False
                result["unresolved_attempts"] = True
            state = (
                "completed" if result["ok"] else "partial" if result.get("members") else "failed"
            )
            for member in result.get("members", []):
                position = member["ordinal"] - 1
                ordinal = ordinals[position]
                if routes:
                    member["requested_route"] = routes[position].record()
                member.update(ordinal=ordinal, id=f"{receipt.id}/{ordinal}")
            if budget_id:
                result["budget"] = await asyncio.to_thread(ledger.status, budget_id)
            return {"batch_id": receipt.id, "generation": receipt.generation, **result}
        except TimeoutError:
            state = "timed_out"
            return {
                "batch_id": receipt.id,
                "ok": False,
                "error": "Swarm reached its generation deadline.",
            }
        except asyncio.CancelledError:
            state = "cancelled"
            raise
        finally:
            try:
                await receipt.record("close", "batch.closed", {"state": state})
            finally:
                self._active_batch = None
