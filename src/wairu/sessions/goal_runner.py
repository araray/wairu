"""Drive recorded goal rounds with the native guarded swarm worker runtime."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from wairu.personas import default_persona_name, resolve_persona
from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.registry import workspace_plugin_config
from wairu.plugins.rune_catalog import RuneCatalog
from wairu.plugins.swarm import LocalSwarm
from wairu.sessions.coding_archive import storage_binding
from wairu.sessions.coding_pool import checked_destination
from wairu.sessions.coding_receipts import pending_interactive
from wairu.sessions.goal_rounds import (
    MAX_ROUNDS,
    deadline_reached,
    effect_for,
    fresh_deadline_seconds,
    prepare_round,
    round_outcome,
    settle_round,
    stop_expired,
)
from wairu.sessions.journal import JournalWriter, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_parent import recorded_swarm_result
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import retry_candidate
from wairu.sessions.swarm_routes import MemberRoute, canonical_worker_route, split_worker_route
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_READS
from wairu.sessions.tool_dispatch import ToolDispatcher
from wairu.sessions.verified_goals import (
    GoalConversationBusy,
    GoalRevisionChanged,
    _stream,
    read_verified_goal,
)
from wairu.sessions.worktrees import Worktrees


@asynccontextmanager
async def goal_model_client(config_path, instance, model):
    from wairu.cli.commands.print_cmd import _create_llmcore

    client = await _create_llmcore(config_path, instance, model)
    try:
        yield client
    finally:
        await client.close()


def select_goal_run(goal, at, *, limit, route, budget, verify_rounds=False, fresh_rounds=False, deadline_seconds=None):
    if goal["at"] != at or goal["state"] != "active":
        raise GoalRevisionChanged("The goal is not active at that revision. Use /goal status.")
    if execution := goal.get("execution"):
        if verify_rounds or fresh_rounds or any(value is not None for value in (limit, route, budget, deadline_seconds)):
            raise ValueError("This goal already has a recorded round limit and route. Resume with its revision alone.")
        route = execution["authority"]["route"]["grant"]
        budget = execution["authority"]["budget"]
        return route, budget, round_outcome(execution)
    else:
        if limit is None or not route or not budget:
            raise ValueError("The first run requires --rounds, --route INSTANCE:MODEL and --budget")
        if type(limit) is not int or not 1 <= limit <= MAX_ROUNDS:
            raise ValueError(f"Choose between 1 and {MAX_ROUNDS} goal rounds")
        route = canonical_worker_route(route)
        split_worker_route(route)
        fresh_deadline_seconds(fresh_rounds, deadline_seconds, limit)
    return route, budget, None


async def _while_busy(journal, workspace, session, at, local_idle):
    while True:
        goal = await asyncio.to_thread(read_verified_goal, journal, workspace, session)
        if goal["at"] != at or goal["state"] != "active":
            return goal
        if deadline_reached(goal.get("execution")):
            return None
        if local_idle() and not await asyncio.to_thread(pending_interactive, journal, workspace, session):
            return None
        await asyncio.sleep(0.20)


async def _runtime(client, journal, workspace, session, assignment, route, budget, config, *, worktree_catalog_digest=None):
    instance, model, _ = split_worker_route(route)
    section = config.get("wairu", {})
    settings = workspace_plugin_config(section.get("plugins")).get("files", {})
    if not settings.get("enabled", True):
        raise ValueError("Verified goal rounds require the native files plugin")
    files = FilesPlugin(settings)
    worker = SubagentsPlugin(section.get("subagents", {}))
    await files.initialize()
    await worker.initialize()
    tools = [tool for tool in files.get_tools() if tool.name in WORKTREE_READS | WORKTREE_EDITS]
    catalog = RuneCatalog(None, tool_policy=section.get("grimoire", {}).get("tool_policy"), register_runes=False)
    catalog.register_plugin("wairu", tools)
    persona = default_persona_name(config)
    allowed = resolve_persona(persona, config).tool_allow if persona else None
    dispatcher = ToolDispatcher(client, session, provider=instance, model=model, tools=tools,
                                coding_loop=True, tool_allow=allowed, continuation_instruction="")
    worker.set_llmcore(client)
    worker.configure_parent(dispatcher=dispatcher, provider=instance, model=model)
    swarm = LocalSwarm(dispatcher, worker, journal=journal, worktree_catalog_digest=worktree_catalog_digest)
    swarm.set_enabled(True, budget_id=budget, routes=[route], guarded_streams=True, worktree_grants=[assignment])
    ledger = BudgetLedger(journal, workspace)
    output_limit = (await asyncio.to_thread(ledger.status, budget))["output_token_limit"]
    resolved = worker.preview_member_route(route, output_limit, guarded_stream=True)
    if not isinstance(resolved, MemberRoute):
        raise ValueError("Goal rounds require one configured provider instance and model")
    destination = checked_destination(client, resolved.target)
    _, policy = worker.review_scope()
    _, worktree_catalog = worker.worktree_scope(admitted_digest=worktree_catalog_digest)
    return swarm, {"route": {**resolved.record(), "destination_revision": destination}, "budget": budget,
                   "store": storage_binding(client), "policy_sha256": contract_digest(policy),
                   "catalog_sha256": contract_digest(worktree_catalog)}


async def _drive_round(swarm, journal, workspace, session, goal, arguments):
    effect = effect_for(goal)

    async def observe():
        return await asyncio.to_thread(recorded_swarm_result, journal, workspace, session, effect)

    admitted, sealed = await observe()
    if sealed is not None:
        return sealed, None
    if not admitted:
        execution = goal["execution"]
        fresh = {"_goal_handoff": execution["round"].get("handoff"), "_goal_deadline": execution["deadline"]} if (
            "deadline" in execution
        ) else {}
        outcome = await swarm.run(**arguments, _parent_effect=effect, _goal_at=goal["at"],
                                  **fresh)
    else:
        sealed = await swarm.reconcile_recorded_parent(effect)
        if sealed is not None:
            return sealed, None
        roster = await asyncio.to_thread(read_swarm, journal, workspace, effect["batch"], reconcile_stops=True)
        members = [m["ordinal"] for m in roster["members"] if retry_candidate(m)]
        outcome = await swarm.resume(effect["batch"], generation=roster["generation"], members=members,
                                     goal_effect=effect, goal_at=goal["at"]) if members else {}
    _, sealed = await observe()
    return sealed, None if sealed is not None else outcome.get("error", "Worker result is unconfirmed")


async def run_verified_goal(client_factory, journal, workspace, session, at, *, limit, route, budget, config,
                            local_idle=None, verify_rounds=False, fresh_rounds=False, deadline_seconds=None):
    """Run an explicit operator invocation under the per-session goal coordinator lease."""
    lease = JournalWriter(journal, workspace, session, "verified-goal", _stream(workspace, session))
    with lease.claim():
        goal = await asyncio.to_thread(read_verified_goal, journal, workspace, session)
        route, budget, outcome = select_goal_run(goal, at, limit=limit, route=route, budget=budget,
                                                verify_rounds=verify_rounds, fresh_rounds=fresh_rounds,
                                                deadline_seconds=deadline_seconds)
        if outcome:
            return {"goal": goal, "outcome": outcome}
        if local_idle is not None and (changed := await _while_busy(journal, workspace, session, at, local_idle)):
            return {"goal": changed, "outcome": "disarmed"}

        async def record_expiry():
            expired = await asyncio.to_thread(stop_expired, journal, workspace, session, at)
            return {"goal": expired, "outcome": round_outcome(expired["execution"])}

        if deadline_reached(goal.get("execution")):
            return await record_expiry()
        if "execution" not in goal:
            worktrees = await asyncio.to_thread(Worktrees, journal, Path(workspace))
            await asyncio.to_thread(worktrees.bind_worker, goal["assignment"])
        instance, model, _ = split_worker_route(route)
        async with client_factory(instance, model) as client:
            catalog = (goal.get("execution") or {}).get("authority", {}).get("catalog_sha256")
            swarm, authority = await _runtime(
                client, journal, workspace, session, goal["assignment"], route, budget, config,
                worktree_catalog_digest=catalog,
            )
            arguments = None
            while True:
                if local_idle is not None and (changed := await _while_busy(journal, workspace, session, at, local_idle)):
                    return {"goal": changed, "outcome": "disarmed"}
                try:
                    if arguments is None:
                        goal, arguments = await asyncio.to_thread(
                            prepare_round, journal, workspace, session, at, authority, limit=limit,
                            verify_rounds=verify_rounds,
                            fresh_rounds=fresh_rounds, deadline_seconds=deadline_seconds,
                        )
                        if arguments is None:
                            return {"goal": goal, "outcome": round_outcome(goal["execution"])}
                        at, limit = goal["at"], None
                        verify_rounds = fresh_rounds = False  # Subsequent rounds use the enrolled policy.
                        deadline_seconds = None
                    if local_idle is not None and (changed := await _while_busy(journal, workspace, session, at, local_idle)):
                        return {"goal": changed, "outcome": "disarmed"}
                    if deadline_reached(goal["execution"]):
                        return await record_expiry()
                    sealed, error = await _drive_round(swarm, journal, workspace, session, goal, arguments)
                except GoalConversationBusy:
                    if local_idle is None:
                        raise
                    continue
                if deadline_reached(goal["execution"]) and (sealed is None or not sealed["ok"]):
                    return await record_expiry()
                if sealed is None:
                    status = await asyncio.to_thread(read_verified_goal, journal, workspace, session)
                    return {"goal": status, "outcome": "pending", "reason": error}
                verification = None
                if sealed["ok"] and goal["execution"].get("verify_rounds"):
                    from wairu.sessions.goal_candidate_checks import verify_worker_candidate

                    verification = await verify_worker_candidate(journal, workspace, session, goal, sealed)
                goal, uninterrupted = await asyncio.to_thread(
                    settle_round, journal, workspace, session, effect_for(goal), sealed, goal["at"], verification,
                )
                if not uninterrupted:
                    return {"goal": goal, "outcome": "disarmed"}
                if outcome := round_outcome(goal["execution"]):
                    return {"goal": goal, "outcome": outcome}
                at, arguments = goal["at"], None
