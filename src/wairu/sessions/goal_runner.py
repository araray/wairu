"""Drive recorded goal rounds with the native guarded swarm worker runtime."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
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
from wairu.sessions.goal_candidate_checks import CandidateChanged
from wairu.sessions.goal_rounds import (
    GoalDeadlineReached,
    deadline_reached,
    effect_for,
    prepare_round,
    round_outcome,
    select_goal_run,
    settle_baseline,
    settle_round,
    stop_expired,
)
from wairu.sessions.goal_run_requests import next_goal_run
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_compaction import admit_worker_compaction, worker_compaction_policy
from wairu.sessions.swarm_parent import recorded_swarm_result
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.swarm_retry import retry_candidate
from wairu.sessions.swarm_routes import MemberRoute, split_worker_route
from wairu.sessions.swarm_worktrees import WORKTREE_SEARCHES, WORKTREE_TOOLS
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


async def _while_busy(journal, workspace, session, at, local_idle, submission=None):
    while True:
        goal = await asyncio.to_thread(read_verified_goal, journal, workspace, session)
        if goal["at"] != at or goal["state"] != "active":
            return goal
        if submission is not None and submission != await asyncio.to_thread(next_goal_run, journal, workspace, session):
            return goal
        if deadline_reached(goal.get("execution")):
            return None
        if local_idle() and not await asyncio.to_thread(pending_interactive, journal, workspace, session):
            return None
        await asyncio.sleep(0.20)


async def _runtime(client, journal, workspace, session, assignment, route, budget, config, *,
                   worktree_catalog_digest=None, worker_capture=None, search=True, code_index=None):
    instance, model, _ = split_worker_route(route)
    section = config.get("wairu", {})
    settings = workspace_plugin_config(section.get("plugins")).get("files", {})
    if not settings.get("enabled", True):
        raise ValueError("Verified goal rounds require the native files plugin")
    files = FilesPlugin(settings)
    worker = SubagentsPlugin(section.get("subagents", {}))
    await files.initialize()
    await worker.initialize()
    names = WORKTREE_TOOLS if search else WORKTREE_TOOLS - WORKTREE_SEARCHES
    tools = [tool for tool in files.get_tools() if tool.name in names]
    catalog = RuneCatalog(None, tool_policy=section.get("grimoire", {}).get("tool_policy"), register_runes=False)
    catalog.register_plugin("wairu", tools)
    persona = default_persona_name(config)
    allowed = resolve_persona(persona, config).tool_allow if persona else None
    dispatcher = ToolDispatcher(client, session, provider=instance, model=model, tools=tools,
                                coding_loop=True, tool_allow=allowed, continuation_instruction="")
    worker.set_llmcore(client)
    worker.configure_parent(dispatcher=dispatcher, provider=instance, model=model)
    swarm = LocalSwarm(dispatcher, worker, journal=journal, worktree_catalog_digest=worktree_catalog_digest,
                       worker_capture=worker_capture)
    index_grant = None
    if code_index is not None:
        index_grant = (await asyncio.to_thread(swarm.preview_code_index, code_index)).grant
        code_index = f"{index_grant['collection']}@{index_grant['generation']}"
    swarm.set_enabled(True, budget_id=budget, routes=[route], guarded_streams=True, worktree_grants=[assignment],
                      code_index=code_index)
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
                   "catalog_sha256": contract_digest(worktree_catalog), **({"worktree_search": 1} if search else {}),
                   **({"code_index": index_grant} if index_grant is not None else {})}


async def _reconcile_goal_swarm(journal, workspace, session, goal, effect, open_sessions):
    receipt = SwarmReceipts(journal, workspace, session, effect["batch"], goal_at=goal["at"])
    return await receipt.reconcile_parent(effect, open_sessions=open_sessions)


async def _drive_round(runtime, journal, workspace, session, goal, arguments, open_sessions):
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
        if baseline := execution["round"].get("baseline_input"):
            fresh["_goal_baseline"] = baseline["checkpoint"]
        if compaction := execution["authority"].get("compaction"):
            fresh["_goal_compaction"] = compaction
        swarm, _ = await runtime()
        outcome = await swarm.run(**arguments, _parent_effect=effect, _goal_at=goal["at"],
                                  **fresh)
    else:
        sealed = await _reconcile_goal_swarm(journal, workspace, session, goal, effect, open_sessions)
        if sealed is not None:
            return sealed, None
        roster = await asyncio.to_thread(read_swarm, journal, workspace, effect["batch"], reconcile_stops=True)
        members = [m["ordinal"] for m in roster["members"] if retry_candidate(m)]
        if "dispatch_paused_at" in roster:
            return None, "Swarm dispatch is paused. Continue the batch before running this goal again."
        if not members:
            return None, "Worker result is unconfirmed"
        swarm, _ = await runtime()
        outcome = await swarm.resume(effect["batch"], generation=roster["generation"], members=members,
                                     goal_effect=effect, goal_at=goal["at"])
    _, sealed = await observe()
    return sealed, None if sealed is not None else outcome.get("error", "Worker result is unconfirmed")


async def _needs_round_client(journal, workspace, session, goal, open_sessions):
    if goal["execution"]["round"]["state"] == "checking_base":
        return False
    effect = effect_for(goal)
    admitted, sealed = await asyncio.to_thread(recorded_swarm_result, journal, workspace, session, effect)
    if admitted and sealed is None:
        roster = await asyncio.to_thread(read_swarm, journal, workspace, effect["batch"], reconcile_stops=True)
        if "dispatch_paused_at" in roster:
            return False
        if open_sessions is not None and roster["state"] == "open":
            from wairu.sessions.swarm_saved_answers import saved_worker_candidates

            receipt = SwarmReceipts(journal, workspace, session, effect["batch"], goal_at=goal["at"])
            receipt.generation = roster["generation"]
            _, candidates = await asyncio.to_thread(saved_worker_candidates, receipt, roster, effect)
            if candidates:
                # Admit the queued request before adopting its existing reply.
                return False
        return any(retry_candidate(member) for member in roster["members"])
    return not admitted


async def _open_goal_runtime(scope, client_factory, lease, goal, route, budget, config, worker_capture):
    journal, workspace, session = lease.journal, lease.workspace, lease.parent
    instance, model, _ = split_worker_route(route)
    saved = (goal.get("execution") or {}).get("authority")
    if saved is None:
        code_index = config.get("wairu", {}).get("goal", {}).get("code_index")
    else:
        index = saved.get("code_index")
        code_index = f"{index['collection']}@{index['generation']}" if index else None
    client = await scope.enter_async_context(client_factory(instance, model))
    swarm, authority = await _runtime(
        client, journal, workspace, session, goal["assignment"], route, budget, config,
        worktree_catalog_digest=saved.get("catalog_sha256") if saved else None,
        worker_capture=worker_capture, search=saved is None or saved.get("worktree_search") == 1, code_index=code_index,
    )
    if grant := authority.get("code_index"):
        from wairu.sessions.swarm_index import bind_review_index

        scoped, _ = await asyncio.to_thread(swarm.plugin.review_scope)
        await scope.enter_async_context(bind_review_index(journal, workspace, scoped,
                                                          collection=grant["collection"], saved=grant))
    if saved is not None:
        if "compaction" in saved:
            authority["compaction"] = saved["compaction"]
        if authority != saved:
            raise JournalConflict("The original goal runner route, store, budget or tool policy changed")
    elif policy := worker_compaction_policy(config.get("wairu", {}).get("swarm_compaction", {})):
        authority["compaction"] = await asyncio.to_thread(admit_worker_compaction, client, lease, policy)
    return swarm, authority


async def run_verified_goal(client_factory, journal, workspace, session, at, *, limit, route, budget, config,
                            local_idle=None, verify_rounds=False, fresh_rounds=False, deadline_seconds=None,
                            submission=None, worker_capture=None, open_sessions=None):
    """Run an explicit operator invocation under the per-session goal coordinator lease."""
    if submission is not None and (submission.at != at or submission.options != {
        "limit": limit, "route": route, "budget": budget, "verify_rounds": verify_rounds,
        "fresh_rounds": fresh_rounds, "deadline_seconds": deadline_seconds,
    }):
        raise GoalRevisionChanged("The queued goal run options differ from the requested execution")
    lease = JournalWriter(journal, workspace, session, "verified-goal", _stream(workspace, session))
    with lease.claim():
        goal = await asyncio.to_thread(read_verified_goal, journal, workspace, session)
        route, budget, outcome = select_goal_run(goal, at, limit=limit, route=route, budget=budget,
                                                verify_rounds=verify_rounds, fresh_rounds=fresh_rounds,
                                                deadline_seconds=deadline_seconds)
        if outcome:
            return {"goal": goal, "outcome": outcome}
        if local_idle is not None and (changed := await _while_busy(journal, workspace, session, at, local_idle, submission)):
            return {"goal": changed, "outcome": "disarmed"}

        async def record_expiry():
            expired = await asyncio.to_thread(stop_expired, journal, workspace, session, at, submission=submission)
            return {"goal": expired, "outcome": round_outcome(expired["execution"])}

        if deadline_reached(goal.get("execution")):
            return await record_expiry()
        baseline = None
        if "execution" not in goal:
            from wairu.sessions.goal_candidate_checks import baseline_input

            worktrees = await asyncio.to_thread(Worktrees, journal, Path(workspace))
            binding = await asyncio.to_thread(worktrees.bind_worker, goal["assignment"])
            baseline = await asyncio.to_thread(baseline_input, worktrees, binding, goal)
        async with AsyncExitStack() as scope:
            opened_runtime = None

            async def runtime():
                nonlocal opened_runtime
                if opened_runtime is None:
                    opened_runtime = await _open_goal_runtime(scope, client_factory, lease, goal, route, budget, config,
                                                               worker_capture)
                return opened_runtime

            arguments = None
            while True:
                if local_idle is not None and (changed := await _while_busy(journal, workspace, session, at, local_idle, submission)):
                    return {"goal": changed, "outcome": "disarmed"}
                try:
                    if arguments is None:
                        execution = goal.get("execution")
                        if execution and execution["round"]["state"] in {"pending", "checking_base"}:
                            authority = execution["authority"]
                            # Validate a queued dispatch before consuming its operator request.
                            if submission is not None and await _needs_round_client(
                                journal, workspace, session, goal, open_sessions,
                            ):
                                _, authority = await runtime()
                        else:
                            _, authority = await runtime()
                        goal, arguments = await asyncio.to_thread(
                            prepare_round, journal, workspace, session, at, authority, limit=limit,
                            verify_rounds=verify_rounds,
                            fresh_rounds=fresh_rounds, deadline_seconds=deadline_seconds,
                            submission=submission, baseline_input=baseline,
                        )
                        submission = baseline = None
                        at, limit = goal["at"], None
                        verify_rounds = fresh_rounds = False  # Subsequent rounds use the enrolled policy.
                        deadline_seconds = None
                        if outcome := round_outcome(goal["execution"]):
                            return {"goal": goal, "outcome": outcome}
                    if local_idle is not None and (changed := await _while_busy(journal, workspace, session, at, local_idle)):
                        return {"goal": changed, "outcome": "disarmed"}
                    if deadline_reached(goal["execution"]):
                        return await record_expiry()
                    if arguments is None:
                        from wairu.sessions.goal_candidate_checks import verify_goal_baseline

                        result = await verify_goal_baseline(journal, workspace, session, goal)
                        goal, uninterrupted = await asyncio.to_thread(settle_baseline, journal, workspace, session, goal, result)
                        if not uninterrupted:
                            return {"goal": goal, "outcome": "disarmed"}
                        if outcome := round_outcome(goal["execution"]):
                            return {"goal": goal, "outcome": outcome}
                        at = goal["at"]
                        continue
                    sealed, error = await _drive_round(runtime, journal, workspace, session, goal, arguments, open_sessions)
                except CandidateChanged as exc:
                    status = await asyncio.to_thread(read_verified_goal, journal, workspace, session)
                    return {"goal": status, "outcome": "pending", "reason": str(exc)}
                except GoalDeadlineReached:
                    return await record_expiry()
                except GoalConversationBusy:
                    if local_idle is None:
                        raise
                    await asyncio.sleep(0.20)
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
