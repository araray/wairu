"""Review, launch and explicitly recover a recorded Darwin Swarm invocation."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from wairu.sessions.coding_pool import CodingPool, checked_destination
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.swarm_parent import darwin_swarm_result, validate_headless_darwin_swarm_scope
from wairu.sessions.swarm_routes import canonical_worker_route, pool_grant, split_worker_route, verify_worker_efforts, worker_grant
from wairu.sessions.tool_routes import ToolRoute


async def prepare_headless_darwin_swarm(client, writer, parent_route, scope, *, selector, budget):
    """Bind the worker route before the new parent can issue a request."""
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.sessions.spending import BudgetLedger

    grant = canonical_worker_route(selector) if selector is not None else worker_grant(
        parent_route.provider, parent_route.model, None,
    )
    pool = pool_grant(grant)
    guarded = budget is not None
    if pool and (not guarded or getattr(client, "supports_guarded_chat_pools", False) is not True):
        raise ValueError("A reviewer pool requires --swarm-budget and llmcore guarded pool streaming.")
    limit = (await asyncio.to_thread(BudgetLedger(writer.journal, writer.workspace).status, budget))[
        "output_token_limit"
    ] if guarded else None
    if pool:
        route = await asyncio.to_thread(CodingPool.preview, client, pool, limit, bind_destinations=True)
    else:
        route = await asyncio.to_thread(SubagentsPlugin.preview_direct_member_route, client, grant, limit, guarded_stream=guarded)
        if route.instance != split_worker_route(grant)[0]:
            raise ValueError("Headless Darwin Swarm needs an exact configured reviewer instance.")
        destination = await asyncio.to_thread(checked_destination, client, route.target)
        route = replace(route, destination_revision=destination)
        await verify_worker_efforts(client, [route])
    saved = {**scope, "budget_id": budget, "routes": [grant], "guarded_streams": guarded, "worker_default": route.record()}
    validate_headless_darwin_swarm_scope(saved)
    return saved


class DarwinSwarm:
    def __init__(self, source, route: FlyDarwinRoute, *, show_default_route=False):
        self.source = source
        self.parent_step = {"tool_route": ToolRoute(route.provider, route.model).receipt()}
        self.show_default_route = show_default_route

    async def review(self, arguments):
        source = self.source
        proposed = await asyncio.to_thread(source.review_proposal, arguments)
        routes = await asyncio.to_thread(source.review_worker_routes, arguments, self.parent_step)
        rows, digest = routes if routes is not None else (None, None)
        default = source.worker_default
        route = None
        if self.show_default_route and isinstance(default, CodingPool):
            route = {"pool": default.name, "members": [
                {"instance": offer["instance"], "model": offer["model"]} for offer in default.offers
            ]}
        elif self.show_default_route and default:
            instance, model, effort = split_worker_route(default.grant)
            route = {"instance": instance, "model": model, **({"effort": effort} if effort else {})}
        review = {
            **(proposed or arguments),
            **({"worker_routes": rows} if rows is not None else {}),
            **({"default_worker_route": route} if route else {}),
            **({"budget": source.budget_id} if source.budget_id else {}),
        }
        return review, digest

    async def execute(self, arguments, effect):
        if any(name.startswith("_") for name in arguments):
            raise ValueError("Internal Swarm arguments are unavailable to the model.")
        return await self.source.run(
            **arguments, _parent_effect=effect, _parent_tool_step=self.parent_step,
            _approved_routes=effect.get("reviewed_routes"),
        )


async def recover_darwin_swarm(source, recording, batch, options):
    receipt = recording.extra.get("darwin_effect") or {}
    if (not recording.pending or receipt.get("swarm", {}).get("batch") != batch
            or receipt["state"] not in {"started", "unknown"}):
        raise ValueError("This Swarm is not pending in the recorded Darwin turn.")
    open_batch, result = await asyncio.to_thread(darwin_swarm_result, recording, receipt)
    if result is not None:
        return result
    recovery = await asyncio.to_thread(source.copy_for_recorded_scope, recording.opening["swarm_scope"])
    effect = receipt["swarm"]
    if open_batch:
        if not options:
            result = await recovery.resume(batch, recover_effect=effect)
            if "batch_id" in result:
                return result
            raise ValueError(result.get("error") or "Inspect the batch and supply its current --generation.")
        if "generation" not in options:
            raise ValueError("Inspect the batch and supply its current --generation.")
        if not (options.get("members") or options.get("restart") or options.get("restart_members")):
            result = await recovery.reconcile_recorded_parent(
                effect, generation=options["generation"], reviewed_at=options.get("reviewed_at"),
            )
            if result is not None:
                return result
        return await recovery.resume(batch, owner_recovery_effect=effect, **options)
    if options:
        raise ValueError("This Swarm has no worker generation. Recover its saved launch by batch ID.")
    invocation = DarwinSwarm(recovery, FlyDarwinRoute.from_extra(recording.opening))
    return await invocation.execute(receipt["swarm_arguments"], effect)
