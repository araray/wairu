"""Review, launch and explicitly recover a recorded Darwin Swarm invocation."""

from __future__ import annotations

import asyncio
from copy import copy

from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.swarm_parent import darwin_swarm_result
from wairu.sessions.tool_routes import ToolRoute


class DarwinSwarm:
    def __init__(self, source, route: FlyDarwinRoute):
        self.source = source
        self.parent_step = {"tool_route": ToolRoute(route.provider, route.model).receipt()}

    async def review(self, arguments):
        source = self.source
        proposed = await asyncio.to_thread(source.review_proposal, arguments)
        routes = await asyncio.to_thread(source.review_worker_routes, arguments, self.parent_step)
        rows, digest = routes if routes is not None else (None, None)
        review = {
            **(proposed or arguments),
            **({"worker_routes": rows} if rows is not None else {}),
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
    recovery = copy(source)
    await asyncio.to_thread(recovery.restore_recorded_scope, recording.opening["swarm_scope"])
    effect = receipt["swarm"]
    if open_batch:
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
