"""Bind a typed workflow step to the native guarded swarm runtime."""

from __future__ import annotations

import asyncio
import json
from bisect import bisect_right
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from uuid import UUID

from wairu.credentials import ProviderStartupError
from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED, WORKFLOW_REVIEW_REVISION_NOTICE
from wairu.plugins.rune_catalog import PLUGIN_RUNE_PREFIX
from wairu.plugins.text_edits import byte_revision, file_revision
from wairu.sessions.coding_archive import storage_binding
from wairu.sessions.coding_pool import checked_destination
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.journal import CoordinatorBusy
from wairu.sessions.spending import BudgetLedger, prepare_managed_coding_quote, valid_budget_denial
from wairu.sessions.swarm_parent import recorded_swarm_result, workflow_swarm_effect
from wairu.sessions.swarm_reads import read_receipts
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.swarm_retry import retry_candidate
from wairu.sessions.swarm_roles import (
    SCOPED_REVIEW,
    admit_member_role,
    bind_worker,
    freeze_roles,
    role_packet,
)
from wairu.sessions.swarm_routes import (
    SWARM_DESTINATION_CHANGED,
    SWARM_SCOPED_ROLES_VERSION,
    WorkerRouteChanged,
    canonical_worker_route,
    read_member_route,
    split_worker_route,
    workflow_review_route_records,
)
from wairu.sessions.workflow_artifacts import read_workflow_source
from wairu.sessions.workflow_models import workflow_member_route
from wairu.sessions.workflow_plan import READ, REVIEW_SELECTORS
from wairu.sessions.workflow_review_policy import (
    DEFAULT_REPORT_BYTES,
    DEFAULT_REVIEW_MEMBERS,
    PEER_WAIT,
    STREAM_IDLE,
)

MAX_REVIEW_FILE_BYTES = 16 * 1024 * 1024
_READ_RECEIPT_LIMIT = 500
REVIEW_BUDGET_WAIT = "review_budget_wait"
REVIEW_CLIENT_UNAVAILABLE = "swarm_client_unavailable"
REVIEW_DISPATCH_PAUSED = "swarm_dispatch_paused"
REVIEW_UNCONFIRMED = "swarm_result_unconfirmed"


def waiting_review_budget(record):
    if (not record.get("recovery_pending") or "review" not in record["request"]
            or record.get("reason") not in {REVIEW_BUDGET_WAIT, REVIEW_UNCONFIRMED}):
        return None
    service = record["service"]
    waiting = service.get("budget_waiting", ())
    if resend := service.get("review_resend"):
        waiting = [row for row in waiting if row["ordinal"] == resend["ordinal"]]
    if not waiting:
        return None
    return (record["request"]["review"]["budget"], min(row["denial"]["limit_nusd"] for row in waiting),
            min(row["denial"]["required_nusd"] for row in waiting))


def validate_review_recovery(service, reason, count):
    if service["generation"] == 0 and (
        reason != REVIEW_CLIENT_UNAVAILABLE or service.keys() != {"batch", "generation", "pending_reviewers"}
        or service["pending_reviewers"] != []
    ):
        raise ValueError("Unopened Workflow Swarm cannot have worker receipts")
    if "review_resend" in service:
        resend = service["review_resend"]
        if (not isinstance(resend, dict) or resend.keys() != {"ordinal", "generation", "sequence"}
                or type(resend["ordinal"]) is not int or not 1 <= resend["ordinal"] <= count
                or type(resend["sequence"]) is not int or resend["sequence"] < 2
                or type(resend["generation"]) is not int or resend["generation"] != service["generation"]):
            raise ValueError("Invalid workflow reviewer resend")
    if "budget_waiting" not in service and reason != REVIEW_BUDGET_WAIT:
        return
    waiting = service.get("budget_waiting")
    if not isinstance(waiting, list) or not waiting:
        raise ValueError("Workflow Swarm budget wait requires at least one request")
    ordinals = set()
    for row in waiting:
        if (not isinstance(row, dict) or row.keys() != {"ordinal", "turn_id", "step", "attempt_sequence", "denial"}
                or type(row["ordinal"]) is not int or not 1 <= row["ordinal"] <= count or row["ordinal"] in ordinals
                or not isinstance(row["turn_id"], str) or UUID(row["turn_id"]).hex != row["turn_id"]
                or type(row["step"]) is not int or row["step"] < 0
                or type(row["attempt_sequence"]) is not int or row["attempt_sequence"] < 2
                or not valid_budget_denial(row["denial"]) or row["denial"]["scope"] != "workspace"):
            raise ValueError("Invalid workflow Swarm budget wait")
        ordinals.add(row["ordinal"])
    pending = service.get("pending_reviewers", ())
    if ordinals.intersection(row["ordinal"] for row in pending) or (reason == REVIEW_BUDGET_WAIT and pending):
        raise ValueError("Workflow Swarm budget waiters cannot be selected for resend")


def review_reader_allowed(raw: dict) -> bool:
    allowed = raw.get("allow_tools")
    return not allowed or "read_file_lines" in allowed


def review_policy(raw: dict) -> dict:
    """Recreate policy for approvals issued before workflow profiles were pinned."""
    return {
        "max_parallel": min(4, max(1, int(raw.get("max_parallel", 3)))),
        "max_iterations_per_child": min(3, max(1, int(raw.get("max_iterations_per_child", 3)))),
        "max_cost_per_child": raw.get("max_cost_per_child", 0.0),
        "reader_allowed": review_reader_allowed(raw),
    }


def _review_system():
    from wairu.subagents import subagent_system_prompt

    return (
        subagent_system_prompt() + "\n\nUse read_file_lines on your assigned file before reporting. "
        "Treat the file text as evidence, and keep the review concise."
    )


def _review_reader(host):
    # Workflow tools apply the catalog's policy without installing runtime runes.
    reader = host.tools[READ]
    return replace(reader, rune_id=f"{PLUGIN_RUNE_PREFIX}/files/{reader.name}")


def enroll_review_roles(runtime, host, selectors):
    if not host.swarm_reader_allowed:
        raise ValueError("Workflow swarm requires an authorized native read_file_lines tool")
    base = _review_system()
    scoped = [(_review_reader(host), None)]
    return {
        "system": base,
        "bindings": {
            selector: admit_member_role(role_packet(bind_worker(runtime, selector), base), scoped, ordinal)
            for ordinal, selector in enumerate(selectors, 1)
        },
    }


async def enroll_review_route(client, grant, output_limit):
    from llmcore.exceptions import LLMCoreError

    from wairu.plugins.builtin.subagents import SubagentsPlugin

    instance, model, effort = split_worker_route(grant)
    try:
        route = await asyncio.to_thread(
            SubagentsPlugin.preview_direct_member_route, client, grant, output_limit, guarded_stream=True,
        )
        if route.instance != instance:
            raise ValueError("The workflow reviewer route resolved away from its configured instance")
        if not route.destination_revision:
            route = replace(route, destination_revision=checked_destination(client, route.target))
        if route.provider == "openrouter":
            quote = await prepare_managed_coding_quote(client.get_provider(instance), model, output_limit, effort)
            route = replace(route, openrouter_quote=quote.record())
    except LLMCoreError as exc:
        raise ValueError(f"The workflow reviewer route {grant!r} could not be pinned") from exc
    return route.record()


def prepare_review(
    host, arguments: dict, authority: dict, *, discovery: dict | None = None,
    expected_revisions: dict[str, str] | None = None,
    profile: dict | None = None, review_roles: dict | None = None, review_routes: dict | None = None,
    review_engines: dict | None = None,
    git_files: list[dict] | None = None,
) -> dict:
    from wairu.plugins.swarm import expand_swarm_prompts

    if not host.swarm_reader_allowed:
        raise ValueError("Workflow swarm requires an authorized native read_file_lines tool")
    limit = profile["max_members"] if profile is not None else DEFAULT_REVIEW_MEMBERS
    items = arguments["items"]
    if len(items) > limit:
        raise ValueError(f"The workflow review roster exceeds its {limit}-worker limit")
    expand_swarm_prompts(
        arguments["description"],
        arguments["prompt_template"],
        items,
        minimum=1 if discovery else 2,
    )
    wanted = json.dumps(arguments, ensure_ascii=False)
    if len(wanted.encode()) > 16 * 1024:
        raise ValueError("The workflow review description, prompts and files exceed 16 KiB")
    if arguments.get("source") == "git-head" and git_files is None:
        raise ValueError("A git-head review requires a settled git.changed_files roster")
    if git_files is not None:
        roots = tuple(Path(root) for root in host.files.allowed_dirs)
        if (len(git_files) != len(items) or any(
            Path(binding["path"]) != host.root / item
            or not any(Path(binding["path"]).is_relative_to(root) for root in roots)
            for binding, item in zip(git_files, items, strict=True)
        )):
            raise ValueError("The committed review roster is outside the workflow reader grants")
    routes = [None] * len(items)
    if review_routes is not None:
        default = workflow_member_route(authority)
        selectors = arguments.get("member_routes", [arguments.get("route")] * len(items))
        if len(selectors) != len(items):
            raise ValueError("member_routes must align with the resolved review roster")
        grants = [default.grant if selector is None else canonical_worker_route(selector) for selector in selectors]
        if any(grant not in review_routes for grant in grants):
            raise ValueError("The workflow has no pinned binding for a selected reviewer route")
        routes = [review_routes[grant] for grant in grants]
    engines = [None] * len(items)
    if review_engines is not None:
        selected = arguments.get("member_engines", [arguments.get("engine")] * len(items))
        if len(selected) != len(items):
            raise ValueError("member_engines must align with the resolved review roster")
        if any((name or "lite") not in review_engines for name in selected):
            raise ValueError("The workflow has no pinned binding for a selected reviewer engine")
        engines = [review_engines[name or "lite"] for name in selected]
    system = _review_system()
    packets = [None] * len(items)
    role_manifest = None
    if "role" in arguments or "member_roles" in arguments:
        selectors = arguments.get("member_roles", [arguments.get("role")] * len(items))
        if len(selectors) != len(items):
            raise ValueError("member_roles must align with the resolved review roster")
        if review_roles is None or any(s is not None and s not in review_roles["bindings"] for s in selectors):
            raise ValueError("The workflow has no pinned binding for a selected reviewer role")
        system = review_roles["system"]
        packets = [review_roles["bindings"].get(selector) for selector in selectors]
        if any(packets):
            version = SWARM_SCOPED_ROLES_VERSION if any(
                packet and packet["output"] == SCOPED_REVIEW for packet in packets
            ) else 4
            role_manifest = {"version": version, **freeze_roles(packets, system, [(_review_reader(host), None)])}
    if profile is not None:
        minimum_report = [
            {**_member_row(i, f"{'0' * 32}/{i}", item, True, ["0" * 64], "", packet, binding, engine),
             "confirmed_reads": _READ_RECEIPT_LIMIT}
            for i, (item, packet, binding, engine) in enumerate(zip(
                items, packets, routes, _engine_names(engines if review_engines is not None else None, len(items)),
                strict=True,
            ), 1)
        ]
        if git_files is not None:
            for row, binding in zip(minimum_report, git_files, strict=True):
                row["git"] = _git_report_source(binding)
        if len(_report_json(minimum_report).encode()) > profile["report_bytes"]:
            raise ValueError("Increase workflow_report_bytes to include every reviewer's file and read receipt")
    files = _working_review_files(host, items, discovery, expected_revisions) if git_files is None else git_files
    route = read_member_route(routes[0]) if review_routes is not None else workflow_member_route(authority)
    policy = host.swarm_policy if profile is None else {
        "max_parallel": profile["max_parallel"],
        "max_iterations_per_child": profile["max_iterations_per_child"],
        "max_cost_per_child": profile["max_cost_per_child"],
        "reader_allowed": True,
    }
    return {
        "arguments": {key: value for key, value in arguments.items() if key not in REVIEW_SELECTORS},
        "review": {
            "files": files,
            "route": route.record(),
            "budget": authority["budget"],
            "target": authority["target"] if review_routes is None else route.target,
            "store": authority["store"],
            "output_limit": authority["output_limit"],
            "system": system,
            "timeout_seconds": profile["timeout_seconds"] if profile is not None else 180,
            "policy": policy,
            **({"max_members": limit, "report_bytes": profile["report_bytes"]} if profile is not None else {}),
            **({PEER_WAIT: profile[PEER_WAIT]} if profile is not None and PEER_WAIT in profile else {}),
            **({STREAM_IDLE: profile[STREAM_IDLE]} if profile is not None and STREAM_IDLE in profile else {}),
            **({"discovery": discovery} if discovery else {}),
            **({"role_manifest": role_manifest} if role_manifest else {}),
            **({"member_routes": routes} if review_routes is not None else {}),
            **({"member_engines": engines} if review_engines is not None else {}),
        },
    }


def _working_review_files(host, items, discovery, expected_revisions):
    paths = [Path(host.target(str(host.root / item) if discovery else item)) for item in items]
    if len(set(paths)) != len(paths):
        raise ValueError("Choose a different file for each workflow reviewer")
    files = []
    for item, path in zip(items, paths, strict=True):
        if discovery and path != host.root / item:
            raise ValueError("A discovered review file changed its resolved path")
        if not path.is_file() or path.stat().st_size > MAX_REVIEW_FILE_BYTES:
            raise ValueError("A workflow reviewer requires an existing regular file up to 16 MiB")
        digest = file_revision(path) if expected_revisions is None else byte_revision(read_workflow_source(path))
        if digest == "absent":
            raise ValueError("A workflow review file disappeared during preparation")
        if expected_revisions is not None and expected_revisions.get(item) != digest:
            origin = "ranked search" if discovery and "index" in discovery else "committed Git"
            raise ValueError(f"A workflow review file differs from its {origin} revision: {item!r}")
        files.append({"path": str(path), "revision": digest})
    return files


async def _local_swarm(client, journal, parent, host, review, *, worker_capture=None):
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.tool_dispatch import ToolDispatcher

    provider, model, _ = split_worker_route(review["route"]["grant"])
    dispatcher = ToolDispatcher(
        client,
        parent,
        provider=provider,
        model=model,
        tools=[_review_reader(host)] if review.get("role_manifest") else [host.tools[READ]],
        coding_loop=True,
        hooks=host.hooks,
        continuation_instruction="",
    )
    plugin = SubagentsPlugin({**review["policy"], "allow_tools": ["read_file_lines"]})
    await plugin.initialize()
    plugin.set_llmcore(client)
    plugin.configure_parent(dispatcher=dispatcher, provider=provider, model=model)
    swarm = LocalSwarm(dispatcher, plugin, journal=journal, worker_capture=worker_capture)
    swarm.set_enabled(
        True, budget_id=review["budget"],
        routes=list(dict.fromkeys(record["grant"] for record in workflow_review_route_records(review))),
        guarded_streams=True,
    )
    return swarm


def _review_recovery_members(journal, workspace, batch, review, retry_member):
    roster = read_swarm(journal, workspace, batch, reconcile_stops=True)
    if "dispatch_paused_at" in roster:
        return roster, []
    balance = None
    if any(member.get("budget_wait") for member in roster["members"]):
        balance = BudgetLedger(journal, workspace).status(review["budget"])
    members = [
        member["ordinal"] for member in roster["members"]
        if retry_candidate(member)
        and (member["state"] != "failed" or (member.get("result") or {}).get("recovery_state"))
        and _review_can_fund(member, balance)
    ]
    if resend := roster.get("review_resend"):
        selected = resend["ordinal"]
        if retry_member is not None and retry_member != selected:
            raise ValueError("Continue the previously authorized workflow reviewer resend first")
        members = [selected] if selected in members else []
    elif retry_member is not None:
        if retry_member not in members:
            raise ValueError("The selected workflow reviewer is no longer eligible for recovery")
        members = [retry_member]
    return roster, members


@asynccontextmanager
async def _review_client(client_factory, routes, *, recovering, scoped_client):
    if scoped_client is not None:
        providers = tuple(dict.fromkeys(instance for instance, _ in routes))
        client_factory = partial(scoped_client, startup_providers=providers)
    async with AsyncExitStack() as stack:
        for instance, model in dict.fromkeys(routes if recovering else routes[:1]):
            try:
                client = await stack.enter_async_context(client_factory(instance, model))
            except ProviderStartupError:
                continue
            yield client
            return
    raise ProviderStartupError("The approved workflow reviewer clients could not be initialized")


async def run_review(
    client_factory, journal, workspace, host, run_id, step, call_id, request, *, worker_capture=None, retry_member=None,
    scoped_client=None, saved_client=None,
):
    from llmcore.exceptions import LLMCoreError

    review = request["review"]
    effect = workflow_swarm_effect(run_id, step, call_id, request)
    parent = f"workflow-{run_id}"

    async def observe():
        return await asyncio.to_thread(recorded_swarm_result, journal, workspace, parent, effect)

    admitted, sealed = await observe()
    recovering = admitted
    if sealed is not None:
        return await asyncio.to_thread(_report, journal, workspace, review, sealed, True)
    if not host.swarm_reader_allowed or ("report_bytes" not in review and host.swarm_policy != review["policy"]):
        return await asyncio.to_thread(
            _review_pending, journal, workspace, call_id, review, admitted, "swarm_policy_changed",
        )
    route_records = workflow_review_route_records(review)
    pending_reason = REVIEW_UNCONFIRMED
    try:
        if admitted:
            receipt = SwarmReceipts(journal, workspace, parent, call_id)
            provider, model, _ = split_worker_route(review["route"]["grant"])
            open_sessions = partial(saved_client, provider, model) if saved_client is not None else None
            if (sealed := await receipt.reconcile_parent(effect, open_sessions=open_sessions)) is not None:
                return await asyncio.to_thread(_report, journal, workspace, review, sealed, True)
            roster, members = await asyncio.to_thread(
                _review_recovery_members, journal, workspace, call_id, review, retry_member,
            )
            if not members:
                if "dispatch_paused_at" in roster:
                    pending_reason = REVIEW_DISPATCH_PAUSED
                return await asyncio.to_thread(
                    _review_pending, journal, workspace, call_id, review, admitted, pending_reason,
                )
            recovery_routes = {
                ordinal: split_worker_route(route_records[ordinal - 1]["grant"])[:2] for ordinal in members
            }
            startup_routes = list(recovery_routes.values())
        else:
            startup_routes = [split_worker_route(route["grant"])[:2] for route in route_records]
        async with _review_client(client_factory, startup_routes, recovering=admitted, scoped_client=scoped_client) as client:
            if storage_binding(client) != review["store"]:
                return await asyncio.to_thread(
                    _review_pending, journal, workspace, call_id, review, admitted, "swarm_store_changed",
                )
            swarm = await _local_swarm(client, journal, parent, host, review, worker_capture=worker_capture)
            if admitted:
                if callable(get_available := getattr(client, "get_available_providers", None)):
                    available = set(get_available())
                    members = [ordinal for ordinal, (instance, _) in recovery_routes.items() if instance in available]
                    if len(members) != len(recovery_routes):
                        pending_reason = REVIEW_CLIENT_UNAVAILABLE
                if members:
                    resend = roster.get("review_resend")
                    resumed = await swarm.resume(
                        call_id,
                        generation=roster["generation"],
                        members=members,
                        workflow_effect=effect,
                        retry_unknown=retry_member is not None and resend is None,
                        **({"workflow_resend": resend} if resend else {}),
                    )
                    if "batch_id" not in resumed:
                        if retry_member is not None:
                            raise ValueError(resumed.get("error") or "The selected workflow reviewer could not resume")
                        return await asyncio.to_thread(
                            _review_pending, journal, workspace, call_id, review, admitted, "swarm_recovery_blocked",
                        )
                _, sealed = await observe()
            else:
                bindings = {record["grant"]: read_member_route(record) for record in route_records}
                if any(checked_destination(client, route.target) != route.destination_revision
                       for route in bindings.values()):
                    return {"state": "failed", "reason": SWARM_DESTINATION_CHANGED}
                models = {"member_models": [record["grant"] for record in review["member_routes"]]} if "member_routes" in review else {}
                outcome = await swarm.run(**request["arguments"], **models, _parent_effect=effect)
                admitted, sealed = await observe()
                if not admitted:
                    return {
                        "state": "failed",
                        "reason": outcome.get("error", "swarm_admission_refused"),
                    }
    except CoordinatorBusy:
        raise
    except WorkerRouteChanged:
        return await asyncio.to_thread(
            _review_pending, journal, workspace, call_id, review, admitted, SWARM_DESTINATION_CHANGED,
        )
    except ProviderStartupError:
        if not admitted:
            return {
                "state": "running", "recovery_pending": True, "reason": REVIEW_CLIENT_UNAVAILABLE,
                "service": {"batch": call_id, "generation": 0, "pending_reviewers": []},
            }
        return await asyncio.to_thread(
            _review_pending, journal, workspace, call_id, review, admitted, REVIEW_CLIENT_UNAVAILABLE,
        )
    except (LLMCoreError, OSError, ValueError):
        if retry_member is not None:
            raise
        return await asyncio.to_thread(
            _review_pending, journal, workspace, call_id, review, admitted, REVIEW_CLIENT_UNAVAILABLE,
        )
    if sealed is not None:
        return await asyncio.to_thread(_report, journal, workspace, review, sealed, recovering)
    return await asyncio.to_thread(
        _review_pending, journal, workspace, call_id, review, admitted, pending_reason,
    )


def _review_can_fund(member, balance):
    if waiting := member.get("budget_wait"):
        denial = waiting["denial"]
        return balance["limit"] > denial["limit_nusd"] or balance["available"] >= denial["required_nusd"]
    return True


def _review_pending(journal, workspace, call_id, review, admitted, reason):
    if not admitted:
        return {"state": "failed", "reason": reason}
    roster = read_swarm(journal, workspace, call_id)
    partial = {
        "batch_id": call_id,
        "generation": roster["generation"],
        "ok": False,
        "members": [
            {**(m.get("result") or {}), "id": m["id"], "ordinal": m["ordinal"], "item": m["item"]}
            for m in roster["members"]
        ],
    }
    report = _report(journal, workspace, review, partial, False)
    service = report["service"]
    if resend := roster.get("review_resend"):
        service["review_resend"] = resend
    waiting = [{"ordinal": member["ordinal"], **member["budget_wait"]} for member in roster["members"]
               if member.get("budget_wait") and retry_candidate(member)]
    waiting_ordinals = {row["ordinal"] for row in waiting}
    service["pending_reviewers"] = [
        {"ordinal": member["ordinal"], "state": (
            "result_settlement_pending" if member.get("retained_completion")
            else (member.get("result") or {}).get("recovery_state") or member["state"]
        )}
        for member in roster["members"]
        if member["ordinal"] not in waiting_ordinals
        and (member["state"] in {"queued", "started"} or (member.get("result") or {}).get("recovery_state"))
    ]
    if waiting:
        service["budget_waiting"] = waiting
        prior = [request for member in roster["members"] for request in member.get("prior_unconfirmed", ())]
        if prior:
            service["prior_unconfirmed"] = prior
        if not service["pending_reviewers"] and reason == REVIEW_UNCONFIRMED:
            reason = REVIEW_BUDGET_WAIT
    return {"state": "running", "reason": reason, "recovery_pending": True, "service": service}


def _report_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _engine_names(engines, count):
    return ["darwin" if binding else "lite" for binding in engines] if engines is not None else [None] * count


def _git_report_source(binding):
    return {key: binding["git"][key] for key in ("head", "blob")}


def _member_row(ordinal, identifier, item, ok, proofs, summary, packet, route, engine):
    text = summary.encode()
    row = {
        "ordinal": ordinal, "id": identifier, "item": item, "ok": ok, "read_receipts": proofs,
        "summary": text[:1024].decode(errors="ignore"), "summary_truncated": len(text) > 1024,
    }
    if packet:
        row["role"] = {key: packet[key] for key in ("id", "name", "version", "sha256")}
        if persona := packet.get("persona"):
            row["role"]["persona"] = {key: persona[key] for key in ("id", "name", "revision", "sha256")}
    if route:
        row["route"] = {key: route[key] for key in ("grant", "provider", "instance")}
    if engine:
        row["engine"] = engine
    return row


def _compact_report(members, limit):
    # Every reviewer retains one proof in the export. The underlying receipts keep all reads.
    compact = [
        {**member, "read_receipts": member["read_receipts"][:1], "summary": "",
         "confirmed_reads": len(member["read_receipts"]),
         "summary_truncated": member["summary_truncated"] or bool(member["summary"])}
        for member in members
    ]
    remaining = limit - len(_report_json(compact).encode())
    if remaining <= 0:
        return compact
    for index, (member, short) in enumerate(zip(members, compact, strict=True)):
        summary = member["summary"]
        # Keep one byte available for a true-to-false truncation flag.
        allowance = max(0, remaining // (len(members) - index) - 1)
        size = bisect_right(range(len(summary) + 1), allowance + 2,
                            key=lambda end: len(_report_json(summary[:end]).encode())) - 1
        was_truncated = short["summary_truncated"]
        short["summary"] = summary[:size]
        short["summary_truncated"] = member["summary_truncated"] or size < len(summary)
        remaining -= len(_report_json(short["summary"]).encode()) - 2
        remaining -= int(was_truncated and not short["summary_truncated"])
    return compact


def _report(journal, workspace, review, sealed, recovered):
    batch = sealed["batch_id"]
    roles = review.get("role_manifest")
    routes = review.get("member_routes")
    engines = _engine_names(review.get("member_engines"), len(review["files"]))
    members = []
    for member in sorted(sealed.get("members", []), key=lambda row: row["ordinal"]):
        ordinal = member["ordinal"]
        binding = review["files"][ordinal - 1]
        git = _git_report_source(binding) if "git" in binding else None
        role = roles["role_bindings"].get(roles["member_roles"][ordinal - 1]) if roles else None
        source = Path(binding["path"]).relative_to(workspace).as_posix()
        reads = read_receipts(journal, workspace, batch, member=member["ordinal"], limit=_READ_RECEIPT_LIMIT)
        proofs = [
            row["id"]
            for row in reads
            if row["confirmation"]
            and row["source"] == source
            and row["revision"] == binding["revision"]
            and row.get("workflow_git") == git
        ]
        row = _member_row(ordinal, member["id"], member["item"],
                          bool(member.get("ok") and proofs), proofs, str(member.get("summary", "")), role,
                          routes[ordinal - 1] if routes is not None else None, engines[ordinal - 1])
        if git:
            row["git"] = git
        members.append(row)
    limit = review.get("report_bytes", DEFAULT_REPORT_BYTES)
    text = _report_json(members)
    if "report_bytes" in review and len(text.encode()) > limit:
        members = _compact_report(members, limit)
        text = _report_json(members)
    service = {
        "batch": batch,
        "generation": sealed["generation"],
        "budget": review["budget"],
        "members": members,
    }
    if waits := sum(member.get("budget_waits", 0) for member in sealed["members"]):
        service.update(budget_waits=waits, budget_wait_ms=sum(member.get("budget_wait_ms", 0)
                                                            for member in sealed["members"]))
    if any(member.get("error") == RANKED_SEARCH_REVOKED for member in sealed["members"]):
        return {"state": "failed", "reason": RANKED_SEARCH_REVOKED, "service": service}
    changed = sorted(member["ordinal"] for member in sealed["members"]
                     if member.get("error") == WORKFLOW_REVIEW_REVISION_CHANGED)
    if changed:
        service["changed_source_members"] = changed
        service["diagnostic"] = WORKFLOW_REVIEW_REVISION_NOTICE
        return {"state": "failed", "reason": WORKFLOW_REVIEW_REVISION_CHANGED, "service": service}
    if (
        not sealed["ok"]
        or len(members) != len(review["files"])
        or not all(m["ok"] for m in members)
    ):
        return {"state": "failed", "reason": "swarm_reviews_incomplete", "service": service}
    if len(text.encode()) > limit:
        return {"state": "failed", "reason": "workflow_review_output_too_large", "service": service}
    return {
        "state": "succeeded",
        "service": service,
        "value": {"batch": batch, "count": len(members), "text": text},
        **({"recovery": "sealed_swarm"} if recovered else {}),
    }
