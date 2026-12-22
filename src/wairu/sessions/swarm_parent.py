"""Join a recorded coding call or workflow step to its one admitted swarm batch."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.deferred_tools import normalize_member_eager_tools, valid_tool_names, validate_worker_tool_schema
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_evidence import validate_foreground_reads, validate_nested_read_targets
from wairu.sessions.swarm_index import parse_review_index, reviewed_index
from wairu.sessions.swarm_member_limits import check_member_timeout
from wairu.sessions.swarm_nested import (
    NESTED_COMPACTION_VERSION,
    NESTED_PEER_VERSION,
    NESTED_WAKE_VERSION,
    NESTED_WORKER_GUIDANCE_VERSION,
    nested_parent_start,
    nested_worker_system_from_config,
    validate_nested_depth,
    validate_nested_findings_policy,
    validate_nested_limit,
    validate_nested_read_policy,
)
from wairu.sessions.swarm_presets import preset_grants, preset_route_bindings, worker_profiles
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_required_paths import (
    require_owned_edit_paths, validate_required_worktree_paths, worktree_paths_by_member,
)
from wairu.sessions.swarm_routes import (
    MemberRoute, manifest_routes, pinned_route, read_member_route, swarm_route_digest, worker_grant,
)
from wairu.sessions.swarm_roles import require_parent_worker_roles
from wairu.sessions.swarm_worktrees import (
    ASSIGNMENT_ID, member_worktrees, required_edit_members, required_worktree_positions, validate_required_edit_worktrees,
)
from wairu.sessions.workflow_parent import (
    require_workflow_effect,
    workflow_effect,
    workflow_effect_receipts,
)


SWARM_READERS = frozenset({"list_dir", "glob", "grep", "read_file", "read_file_lines", "read_file_ranges"})
SWARM_BATCH_LIMIT = "max_batches_per_turn"
SWARM_BATCH_LIMIT_MESSAGE = (
    "This turn used its Swarm batch allowance. Use the saved results. "
    "A new batch requires a new turn."
)
_HEADLESS_NESTED_FIELDS = (
    "nested_reviewers", "nested_depth", "nested_read_policy", "nested_findings_policy", "nested_worker_system",
    "nested_compaction", "nested_read_targets",
)


def swarm_batch_limit(value):
    if type(value) is not int or value < 0:
        raise ValueError("Swarm max_batches_per_turn must be a nonnegative integer.")
    return value


def validate_review_readers(names):
    if not names or not valid_tool_names(names) or names != sorted(names) or not set(names) <= SWARM_READERS:
        raise ValueError("Swarm readers must be distinct built-in read tools: " + ", ".join(sorted(SWARM_READERS)))


def headless_swarm_scope(budget, route=None, *, compaction=None, worker_tool_schema=None, worktrees=None,
                         required_edits=None, required_worktree_paths=None, review_readers=None, require_reads=False,
                         max_batches_per_turn=0,
                         nested=None):
    return {
        "allow_fork": False, "allow_peers": False, "peer_group": None, "budget_id": budget,
        "routes": [route] if route else [], "roles": [], "guarded_streams": budget is not None, "history": None,
        **({"worker_compaction": compaction} if compaction else {}),
        **({"worker_tool_schema": worker_tool_schema} if worker_tool_schema else {}),
        **({"worktree_grants": worktrees} if worktrees else {}),
        **({"required_edit_worktrees": required_edits} if required_edits else {}),
        **({"required_worktree_paths": required_worktree_paths} if required_worktree_paths else {}),
        **({"review_readers": review_readers} if review_readers is not None else {}),
        **({"require_reads": True} if require_reads else {}),
        **({SWARM_BATCH_LIMIT: max_batches_per_turn} if max_batches_per_turn else {}),
        **(nested or {}),
    }


def _headless_base_scope(scope, route):
    roles = {}
    if "worker_role_bindings" in scope:
        roles = {"roles": scope["roles"], "worker_role_bindings": scope["worker_role_bindings"]}
    return {
        **headless_swarm_scope(
            scope["budget_id"], route, compaction=scope.get("worker_compaction"),
            worker_tool_schema=scope.get("worker_tool_schema"), worktrees=scope.get("worktree_grants"),
            required_edits=scope.get("required_edit_worktrees"), required_worktree_paths=scope.get("required_worktree_paths"),
            review_readers=scope.get("review_readers"),
            require_reads=scope.get("require_reads", False),
            max_batches_per_turn=scope.get(SWARM_BATCH_LIMIT, 0),
            nested={key: scope[key] for key in _HEADLESS_NESTED_FIELDS if key in scope},
        ),
        **roles,
        **({"darwin_worker_policy": scope["darwin_worker_policy"]} if "darwin_worker_policy" in scope else {}),
        **({"darwin_follow_history_bytes": scope["darwin_follow_history_bytes"]} if "darwin_follow_history_bytes" in scope else {}),
    }


def validate_headless_swarm_scope(scope, budget, pool):
    validate_swarm_scope(scope, None)
    routes = scope["routes"]
    route = routes[0] if len(routes) == 1 else None
    if ((budget is not None) != (route is not None) or (pool and route != f"pool:{pool}")
            or (not pool and route and route.startswith("pool:"))
            or scope["budget_id"] != budget or scope != _headless_base_scope(scope, route)):
        raise ValueError("Invalid headless swarm reader or spending scope")


def validate_headless_darwin_swarm_scope(scope):
    if "worker_default" not in scope:
        validate_headless_swarm_scope(scope, None, None)
        return
    validate_swarm_scope(scope, None)
    route = read_member_route(scope["worker_default"])
    if not route.destination_bindings() or (isinstance(route, MemberRoute) and route.openrouter_quote is not None):
        raise ValueError("Headless Darwin Swarm requires an exact recorded reviewer destination")
    base = _headless_base_scope(scope, route.grant)
    if scope != {**base, "worker_default": route.record()}:
        raise ValueError("Invalid recorded headless Darwin Swarm route or budget")


def prepare_headless_swarm_scope(client, runtime, journal, workspace, scope, darwin_config, role_selectors):
    from pathlib import Path

    from wairu.sessions.swarm_darwin import admit_darwin_binding
    from wairu.sessions.swarm_roles import archive_worker_roles
    from wairu.sessions.worktrees import Worktrees

    saved = dict(scope)
    if "nested_reviewers" in scope:
        settings = (getattr(client, "config", None) or {}).get("wairu", {}).get("subagents", {})
        saved["nested_worker_system"] = nested_worker_system_from_config(settings, runtime)
        if scope.get("worker_compaction"):
            saved["nested_compaction"] = NESTED_COMPACTION_VERSION
    if grants := scope.get("worktree_grants"):
        assignments = Worktrees(journal, Path(workspace))
        for assignment in grants:
            binding = assignments.bind_worker(assignment)
            if paths := scope.get("required_worktree_paths", {}).get(assignment):
                require_owned_edit_paths(binding, paths)
    if darwin_config is not None:
        from wairu.sessions.swarm_darwin_archive import DEFAULT_FOLLOW_HISTORY_BYTES, validate_follow_history_bytes

        saved["darwin_worker_policy"] = admit_darwin_binding(
            client, darwin_config, runtime, guarded=scope["guarded_streams"],
            pooled=any(route.startswith("pool:") for route in scope["routes"]),
        )
        saved["darwin_follow_history_bytes"] = validate_follow_history_bytes(
            darwin_config.get("follow_history_bytes", DEFAULT_FOLLOW_HISTORY_BYTES),
        )
    if role_selectors:
        roles = archive_worker_roles(runtime, role_selectors, worktrees=grants)
        saved.update(roles=list(roles), worker_role_bindings=roles)
    validate_swarm_scope(saved, None)
    return saved


def validate_swarm_scope(scope, session):
    flags = {"allow_fork", "allow_peers", "guarded_streams"}
    grants = {"routes", "roles"}
    selectors = {"peer_group", "budget_id"}
    optional = {"worktree_grants", "worker_compaction", "nested_reviewers", "nested_depth", "nested_compaction",
                "nested_worker_system", "nested_read_policy", "nested_findings_policy", "nested_read_targets",
                "nested_peers", "nested_peer_group", "nested_peer_wakes", "task_board", "task_proposals",
                "worker_preset", "worker_preset_routes", "worker_default", "code_index", "member_timeout_seconds",
                "board_draft_checks", "foreground_draft_checks", "required_edit_worktrees", "required_worktree_paths",
                "worker_tool_schema",
                "darwin_worker_policy", "darwin_follow_history_bytes", "worker_role_bindings", "review_readers", "require_reads",
                SWARM_BATCH_LIMIT}
    if not isinstance(scope, dict) or set(scope) - optional != flags | grants | selectors | {"history"}:
        raise ValueError("Invalid recorded swarm scope")
    if "member_timeout_seconds" in scope:
        check_member_timeout(scope["member_timeout_seconds"])
    if SWARM_BATCH_LIMIT in scope and not swarm_batch_limit(scope[SWARM_BATCH_LIMIT]):
        raise ValueError("A recorded Swarm batch limit must be positive.")
    if "worker_tool_schema" in scope:
        validate_worker_tool_schema(scope["worker_tool_schema"])
    if "review_readers" in scope:
        validate_review_readers(scope["review_readers"])
    if "require_reads" in scope and (
        scope["require_reads"] is not True or "read_file_lines" not in scope.get("review_readers", ())
        or any(scope.get(key) for key in ("worktree_grants", "task_board", "allow_peers", "peer_group", "nested_reviewers"))
    ):
        raise ValueError("Required source ranges need a recorded read-only Swarm grant with read_file_lines")
    if "darwin_worker_policy" in scope:
        from wairu.sessions.swarm_darwin import read_darwin_binding

        if not scope.get("worktree_grants") or read_darwin_binding(scope["darwin_worker_policy"]).get("workflow_reader"):
            raise ValueError("The foreground Darwin grant requires managed writer worktrees")
    if "darwin_follow_history_bytes" in scope:
        from wairu.sessions.swarm_darwin_archive import validate_follow_history_bytes

        if "darwin_worker_policy" not in scope:
            raise ValueError("A Darwin history limit requires a recorded Darwin worker grant")
        validate_follow_history_bytes(scope["darwin_follow_history_bytes"])
    if "worker_compaction" in scope:
        from wairu.sessions.swarm_compaction import validate_worker_compaction_policy

        validate_worker_compaction_policy(scope["worker_compaction"])
    if "worktree_grants" in scope:
        assignments = scope["worktree_grants"]
        if (
            not isinstance(assignments, list) or not assignments
            or any(not isinstance(a, str) or not ASSIGNMENT_ID.fullmatch(a) for a in assignments)
            or len(set(assignments)) != len(assignments)
        ):
            raise ValueError("Invalid recorded worktree grants")
    if "required_edit_worktrees" in scope:
        validate_required_edit_worktrees(scope["required_edit_worktrees"], scope.get("worktree_grants", ()))
    if "required_worktree_paths" in scope:
        validate_required_worktree_paths(scope["required_worktree_paths"], scope.get("worktree_grants", ()))
    if any(type(scope[key]) is not bool for key in flags):
        raise ValueError("Invalid recorded swarm switches")
    if "code_index" in scope:
        parse_review_index(scope["code_index"])
        if "worktree_grants" in scope or "nested_reviewers" in scope:
            raise ValueError("Recorded swarm code search requires independent read-only reviewers")
    if "task_board" in scope:
        from wairu.sessions.swarm_tasks import validate_binding

        validate_binding(scope["task_board"])
        if not scope["guarded_streams"] or not scope["budget_id"]:
            raise ValueError("Task boards require a guarded workspace budget")
    if "task_proposals" in scope:
        from wairu.sessions.swarm_task_proposals import SUPPORTED_PROTOCOLS

        if ("task_board" not in scope or type(scope["task_proposals"]) is not int
            or scope["task_proposals"] not in SUPPORTED_PROTOCOLS):
            raise ValueError("Task proposals require the recorded guarded board grant")
    if "board_draft_checks" in scope:
        validate_board_draft_grants(scope["board_draft_checks"], scope.get("worktree_grants"), scope.get("task_proposals"))
    if "foreground_draft_checks" in scope:
        validate_foreground_draft_grants(scope["foreground_draft_checks"], scope.get("worktree_grants"))
        if {"board_draft_checks", "task_board"} & scope.keys():
            raise ValueError("Choose foreground or board draft check grants")
    if any(not isinstance(scope[key], list) or any(not isinstance(item, str) or not item for item in scope[key])
           for key in grants):
        raise ValueError("Invalid recorded swarm grants")
    if "worker_role_bindings" in scope:
        from wairu.sessions.swarm_roles import read_worker_roles

        read_worker_roles(scope["roles"], scope["worker_role_bindings"], worktrees=scope.get("worktree_grants"))
    if "worker_preset" in scope:
        profiles = worker_profiles(scope["worker_preset"])
        preset_route_bindings(profiles, scope.get("worker_preset_routes"))
        if (scope["allow_fork"] or "worktree_grants" in scope
                or preset_grants(profiles) != (scope["routes"], scope["roles"])):
            raise ValueError("Recorded swarm grants differ from the admitted preset")
    elif "worker_preset_routes" in scope:
        raise ValueError("Recorded worker routes have no swarm preset")
    if "worker_default" in scope:
        default = read_member_route(scope["worker_default"])
        guarded = scope["guarded_streams"]
        if (not pinned_route(default) or "worker_preset" in scope
                or (scope["routes"] and default.grant not in scope["routes"])
                or (guarded and not default.destination_bindings())
                or (isinstance(default, CodingPool) and (not guarded or not scope["budget_id"]))):
            raise ValueError("Invalid recorded default worker route")
    if any(scope[key] is not None and (not isinstance(scope[key], str) or not scope[key]) for key in selectors):
        raise ValueError("Invalid recorded swarm group or budget")
    if "nested_reviewers" in scope:
        validate_nested_limit(scope["nested_reviewers"])
        if not scope["guarded_streams"] or not scope["budget_id"] or "worktree_grants" in scope:
            raise ValueError("Nested review grants require guarded read-only workers and a workspace budget")
    if "nested_worker_system" in scope:
        system = scope["nested_worker_system"]
        if "nested_reviewers" not in scope or (system is not None and (not isinstance(system, str) or not system.strip())):
            raise ValueError("Nested worker guidance requires a nested review grant")
    if "nested_read_policy" in scope:
        validate_nested_read_policy(scope["nested_read_policy"])
        if "nested_reviewers" not in scope:
            raise ValueError("A nested read policy requires a nested review grant")
    if "nested_findings_policy" in scope:
        validate_nested_findings_policy(scope["nested_findings_policy"], scope.get("nested_read_policy"))
    if "nested_read_targets" in scope and (
        scope["nested_read_targets"] is not True or scope.get("nested_read_policy") != "required" or scope.get("require_reads")
    ):
        raise ValueError("Nested source targets require a root Swarm grant with required nested reads.")
    if "nested_depth" in scope:
        validate_nested_depth(scope["nested_depth"])
        if "nested_reviewers" not in scope:
            raise ValueError("Nested depth requires --nested-reviewers")
    if "nested_compaction" in scope and (
        type(scope["nested_compaction"]) is not int or scope["nested_compaction"] != NESTED_COMPACTION_VERSION
        or not {"nested_reviewers", "worker_compaction"} <= scope.keys()
    ):
        raise ValueError("Nested compaction requires a recorded nested review and compaction grant")
    if "nested_peers" in scope and (
        type(scope["nested_peers"]) is not int or scope["nested_peers"] != NESTED_PEER_VERSION
        or "nested_reviewers" not in scope or not scope["allow_peers"]
    ):
        raise ValueError("Nested peer messaging requires a recorded nested review and peer grant")
    if "nested_peer_group" in scope and (
        "nested_reviewers" not in scope or not scope["peer_group"] or scope["nested_peer_group"] != scope["peer_group"]
    ):
        raise ValueError("Nested peer groups require a recorded nested review and matching group grant")
    if "nested_peer_wakes" in scope and (
        "nested_peer_group" not in scope or type(scope["nested_peer_wakes"]) is not int
        or scope["nested_peer_wakes"] != NESTED_WAKE_VERSION
    ):
        raise ValueError("Nested peer wakes require a recorded review tree and peer group")
    if (history := scope["history"]) is not None:
        if (not scope["allow_fork"] or not isinstance(history, dict)
            or set(history) != {"session", "message_ids", "digest", "provider", "model"}
            or history["session"] != session or not isinstance(history["message_ids"], list)
            or any(not isinstance(item, str) or not item for item in history["message_ids"])
            or any(not isinstance(history[key], str) or not history[key] for key in ("digest", "provider", "model"))):
            raise ValueError("Invalid recorded swarm fork prefix")


def validate_board_draft_grants(pins, grants, protocol):
    from wairu.sessions.swarm_task_proposals import SPEC_BOARD_TASKS
    from wairu.sessions.worktree_verifiers import valid_profile_draft_pin

    if (protocol != SPEC_BOARD_TASKS or not isinstance(pins, dict) or not pins or not grants
            or pins.keys() - set(grants) or any(not valid_profile_draft_pin(pin) or pin["assignment"] != assignment
                or pin["head"] != pin["base"] or "check_base" in pin for assignment, pin in pins.items())):
        raise ValueError("Board draft checks require named profile checks on explicitly granted worktrees.")


def board_draft_bindings(bindings, grants):
    return {str(i): grants[row["assignment"]] for i, row in enumerate(bindings, 1)
            if row and row["assignment"] in grants}


def validate_foreground_draft_grants(pins, grants):
    from wairu.sessions.worktree_verifiers import valid_profile_draft_pin

    if (not isinstance(pins, dict) or not pins or not grants or pins.keys() - set(grants)
            or any(not valid_profile_draft_pin(pin) or pin["assignment"] != assignment
                   or pin["head"] != pin["base"] for assignment, pin in pins.items())):
        raise ValueError("Foreground draft checks require named profile checks on explicitly granted worktrees.")


def foreground_draft_bindings(bindings, grants):
    from wairu.sessions.worktree_verifiers import continue_profile_draft_pin

    fresh, continued = {}, {}
    for ordinal, binding in enumerate(bindings, 1):
        if binding and (pin := grants.get(binding["assignment"])):
            if binding["base"] != pin["base"]:
                raise ValueError("The selected writer's original draft check base changed")
            if "checkpoint" in binding:
                continued[str(ordinal)] = continue_profile_draft_pin(pin, binding)
            else:
                fresh[str(ordinal)] = pin
    return fresh, continued


def swarm_effect(turn, step, call, batch=None, *, reviewed_routes=None):
    return {
        "batch": batch or uuid4().hex,
        "turn": turn.id,
        "step": step,
        "call_id": call["id"],
        "arguments_sha256": contract_digest(call["arguments"]),
        "scope_sha256": contract_digest(turn.opened["swarm_scope"]),
        **({"reviewed_routes": reviewed_routes} if reviewed_routes is not None else {}),
        **({"board_tasks": call["arguments"]["board_tasks"]} if "board_tasks" in call["arguments"] else {}),
    }


def darwin_swarm_effect(recording, invocation: str, arguments: dict, reviewed_routes: str | None):
    identity = {
        "darwin_invocation": invocation,
        "turn": recording.writer.id,
        "arguments_sha256": contract_digest(arguments),
        "scope_sha256": contract_digest(recording.opening["swarm_scope"]),
        **({"reviewed_routes": reviewed_routes} if reviewed_routes is not None else {}),
    }
    return {**identity, "batch": contract_digest(identity)[:32]}


def coding_swarm_effects(turn, *, pending=False):
    """Original swarm calls bound to this recorded coding turn."""
    return [
        swarm for key, effect in turn.effects.copy().items()
        if (not pending or key not in turn.results) and (swarm := (effect.get("proof") or {}).get("swarm"))
    ]


def coding_swarm_batch_usage(turn):
    if not (limit := (turn.opened.get("swarm_scope") or {}).get(SWARM_BATCH_LIMIT)):
        return None
    # A hook can make a call non-recoverable, but its recorded start
    # still consumed an authorization. Count those starts as well.
    started = sum(
        any(call["id"] == effect["call_id"] and call["name"] == "agent_swarm"
            for call in turn.steps.get(effect.get("step"), {}).get("calls", ()))
        for effect in turn.effects.values()
    )
    return {"started": started, "limit": limit}


def workflow_swarm_effect(run, step, call_id, request):
    return {**workflow_effect(run, step, call_id, request), "batch": call_id, "review": request["review"]}


def _require_workflow_effect(db, receipt, effect, opened):
    request = require_workflow_effect(db, receipt, effect, tool="swarm.review")
    _check_workflow_batch(effect, opened, request)


def workflow_parent_start(db, receipt, effect, opened):
    request, start, approval = workflow_effect_receipts(db, receipt, effect, tool="swarm.review")
    _check_workflow_batch(effect, opened, request)
    return {"kind": "workflow", "run_id": effect["workflow"], "step": effect["step"],
            "start_sequence": start, "approval_sequence": approval}


def _check_workflow_batch(effect, opened, request):
    from wairu.sessions.swarm_routes import workflow_review_route_records

    run, step, call_id = effect["workflow"], effect["step"], effect["call_id"]
    if effect != workflow_swarm_effect(run, step, call_id, request):
        raise ValueError("Swarm batch differs from the approved workflow request")
    review = request["review"]
    if opened is not None and (
        any(opened.get(key) != value for key, value in request["arguments"].items())
        or opened.get("budget_id") != review["budget"]
        or opened.get("wait_for_peer_reservations", False) != review.get("wait_for_peer_reservations", False)
        or opened.get("member_routes") != workflow_review_route_records(review)
        or any(
            key in opened for key in (
                "steering", "peer_messages", "peer_group", "worktree_binding", "fork", "continuations", "worker_compaction",
                "task_board",
            )
        )
    ):
        raise ValueError("Swarm admission differs from the approved roster or route")
    if opened is not None:
        if opened.get("member_engines") != review.get("member_engines"):
            raise ValueError("Swarm admission differs from the approved reviewer engines")
        role_fields = {"member_roles", "role_bindings", "default_system", "reader_catalog"}
        roles = review.get("role_manifest")
        if ((roles and any(opened.get(key) != roles[key] for key in role_fields | {"version"}))
                or (not roles and role_fields.intersection(opened))):
            raise ValueError("Swarm admission differs from the approved workflow reviewer roles")
    if opened is not None and "report_bytes" in review:
        admitted = opened["policy"]
        approved = review["policy"]
        if (
            len(opened["items"]) > review["max_members"]
            or (admitted["parallel"], admitted["iterations"], admitted["cost_limit"])
            != (approved["max_parallel"], approved["max_iterations_per_child"], approved["max_cost_per_child"] or None)
        ):
            raise ValueError("Swarm admission differs from the approved workflow capacity")


def require_parent_effect(db, receipt, effect, *, opened=None):
    """Verify the live parent admission inside the batch-opening transaction."""
    if "goal" in effect:
        from wairu.sessions.goal_rounds import require_goal_effect

        require_goal_effect(db, receipt, effect, opened=opened, current=opened is not None)
        return
    if "workflow" in effect:
        _require_workflow_effect(db, receipt, effect, opened)
        return
    if "root_batch" in effect:
        nested_parent_start(db, receipt, effect, opened, current=True)
        return
    if "darwin_invocation" in effect:
        darwin_parent_start(db, receipt, effect, opened=opened, current=True)
        return
    coding_parent_start(db, receipt, effect, opened=opened)
    call_key = f"{effect['step']}/{effect['call_id']}"
    if db.execute(
        "SELECT 1 FROM events WHERE stream=? AND (kind IN ('archive.requested','turn.closed') OR command=?)",
        (effect["turn"], f"tool.result/{call_key}"),
    ).fetchone():
        raise ValueError("Swarm batch is outside the recorded parent call")


def require_foreground_swarm(db, owner, manifest, conversation):
    """Resolve a private review input to its original recorded chat call."""
    from wairu.sessions.conversation_index import conversation_parent

    effect = manifest.get("parent_effect")
    if (not conversation or owner.parent != conversation or not isinstance(effect, dict)
            or not isinstance(effect.get("turn"), str) or {"goal", "workflow", "root_batch"} & effect.keys()
            or conversation_parent(db, owner.workspace, effect["turn"], include_darwin="darwin_invocation" in effect)
            != conversation):
        raise ValueError("Select a recorded Swarm launched by this conversation.")
    coding_parent_start(db, owner, effect, opened=manifest)


def coding_parent_start(db, receipt, effect, *, opened=None):
    """Verify the original scoped invocation even after the parent settles."""
    if "darwin_invocation" in effect:
        return darwin_parent_start(db, receipt, effect, opened=opened)
    parent = db.execute(
        "SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='coding'",
        (effect["turn"], receipt.workspace),
    ).fetchone()
    if parent is None or effect["batch"] != receipt.id:
        raise ValueError("Swarm batch has no matching recorded parent")
    opening = db.execute(
        "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='turn.opened'", (effect["turn"],),
    ).fetchone()
    parent_scope = json.loads(opening["body"]) if opening else {}
    call_key = f"{effect['step']}/{effect['call_id']}"
    started = db.execute(
        "SELECT seq, body FROM events WHERE stream=? AND command=? AND kind='effect.started'",
        (effect["turn"], f"effect.started/{call_key}"),
    ).fetchone()
    if (started is None or parent_scope.get("llmcore_session_id") != receipt.parent
        or contract_digest(parent_scope.get("swarm_scope")) != effect["scope_sha256"]
        or json.loads(started["body"]).get("proof") != {"swarm": effect}):
        raise ValueError("Swarm batch is outside the recorded parent call")
    if opened is not None:
        scope = parent_scope["swarm_scope"]
        if history := opened.get("fork"):
            from wairu.sessions.swarm_history import parent_fork_dialogue

            if history.get("dialogue") != parent_fork_dialogue(parent_scope):
                raise ValueError("The Swarm fork dialogue differs from the recorded parent")
        if reviewed := effect.get("reviewed_routes"):
            request = db.execute(
                "SELECT body FROM events WHERE stream=? AND command=? AND seq<?",
                (effect["turn"], f"approval.requested/{call_key}", started["seq"]),
            ).fetchone()
            if ((request and json.loads(request["body"]).get("swarm_routes_sha256") != reviewed)
                    or swarm_route_digest(manifest_routes(opened), continuation_records(opened)) != reviewed):
                raise ValueError("Swarm routes differ from the approved routing")
        inherited = opened.get("inherited_worker_route")
        check_launch = ("worker_tool_schema" in scope or "member_tool_schema_eager" in opened.get("worker_tool_schema", {})
                        or "darwin_worker_policy" in scope or "member_engines" in opened
                        or "worker_role_bindings" in scope
                        or "required_worktree_paths" in scope
                        or "require_reads" in scope or "foreground_required_reads" in opened
                        or "nested_read_targets" in scope or "nested_read_targets" in opened)
        if inherited or check_launch:
            step = effect["step"]
            settled = db.execute(
                "SELECT body FROM events WHERE stream=? AND seq<? AND command IN (?,?)",
                (effect["turn"], started["seq"], f"attempt.settled/{step}", f"attempt.reconciled/{step}"),
            ).fetchone()
            attempt = json.loads(settled["body"]) if settled else {}
            call = next((c for c in attempt.get("calls", ()) if (c["name"], c["id"]) == (
                "agent_swarm", effect["call_id"],
            )), None)
        if inherited:
            route = worker_grant(inherited["instance"], inherited["model"], None)
            if (attempt.get("tool_route") != inherited or call is None
                    or {"model", "member_models"} & call["arguments"].keys() or call["arguments"].get("fork")
                    or parent_scope.get("budget_id") or (scope["routes"] and route not in scope["routes"])
                    or "worker_default" in scope or "worker_preset" in scope or scope["guarded_streams"]):
                raise ValueError("Inherited worker route differs from the recorded parent request or grant")
        if check_launch:
            if call is None:
                raise ValueError("Swarm worker policy requires the recorded parent proposal")
            _require_worker_tool_schema(scope, opened, call["arguments"])
            _require_worker_engines(scope, opened, call["arguments"])
            require_parent_worker_roles(scope, opened, call["arguments"])
            _require_foreground_reads(scope, opened, call["arguments"])
            _require_nested_read_targets(scope, opened, call["arguments"])
        _require_scope_manifest(scope, receipt, effect, opened, call["arguments"] if check_launch else {})
    return started["seq"]


def darwin_parent_start(db, receipt, effect, *, opened=None, current=False):
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute

    rows = db.execute(
        """SELECT e.seq, e.kind, e.body, s.category FROM streams AS s JOIN events AS e ON e.stream=s.id
           WHERE s.id=? AND s.workspace=? AND s.category IN (?, ?) AND (
               e.seq=1 OR (e.kind='darwin.checkpoint' AND json_extract(e.body, '$.darwin_effect.id')=?
                   AND json_extract(e.body, '$.darwin_effect.state')='started'))
           ORDER BY e.seq LIMIT 2""",
        (effect["turn"], receipt.workspace, INTERACTIVE_DARWIN_RECORDING, DARWIN_RECORDING, effect["darwin_invocation"]),
    ).fetchall()
    if len(rows) != 2 or rows[0]["kind"] != "darwin.opened" or effect["batch"] != receipt.id:
        raise ValueError("Swarm batch has no matching recorded Darwin parent")
    opening, started = (json.loads(row["body"]) for row in rows)
    invocation = started["darwin_effect"]
    scope = opening.get("swarm_scope")
    arguments = invocation.get("swarm_arguments")
    if (opening.get("swarm_session_id") != receipt.parent or not isinstance(scope, dict)
            or invocation["tool"] != "agent_swarm" or invocation.get("swarm") != effect
            or not isinstance(arguments, dict) or effect["arguments_sha256"] != contract_digest(arguments)
            or effect["scope_sha256"] != contract_digest(scope)):
        raise ValueError("Swarm batch is outside the recorded Darwin parent call")
    if current:
        event = db.execute(
            """SELECT kind, body FROM events WHERE stream=? AND (
                 kind IN ('darwin.completed', 'darwin.abandoned')
                 OR (kind='darwin.checkpoint' AND json_type(body, '$.darwin_effect') IS NOT NULL))
               ORDER BY seq DESC LIMIT 1""",
            (effect["turn"],),
        ).fetchone()
        active = json.loads(event["body"]).get("darwin_effect") if event["kind"] == "darwin.checkpoint" else None
        if active != invocation:
            raise ValueError("The recorded Darwin parent is no longer waiting for the swarm")
    if opened is not None:
        if opened.get("budget_id") != scope["budget_id"] or opened.get("fork"):
            raise ValueError("Swarm budget or history differs from the recorded Darwin grant")
        if (reviewed := effect.get("reviewed_routes")) and (
                swarm_route_digest(manifest_routes(opened), continuation_records(opened)) != reviewed):
            raise ValueError("Swarm routes differ from the approved Darwin routing")
        _require_worker_tool_schema(scope, opened, arguments)
        _require_worker_engines(scope, opened, arguments)
        require_parent_worker_roles(scope, opened, arguments)
        _require_foreground_reads(scope, opened, arguments)
        _require_nested_read_targets(scope, opened, arguments)
        if inherited := opened.get("inherited_worker_route"):
            route = FlyDarwinRoute.from_extra(opening)
            if (inherited != {"instance": route.provider, "model": route.model}
                    or {"model", "member_models"} & arguments.keys() or arguments.get("fork")
                    or "worker_default" in scope or "worker_preset" in scope or scope["guarded_streams"]):
                raise ValueError("Inherited worker route differs from the recorded Darwin grant")
        if rows[0]["category"] == DARWIN_RECORDING and (binding := scope.get("worker_default")) is not None:
            from wairu.sessions.swarm_streams import GUARDED_WORKER_TRANSPORT

            admitted = read_member_route(binding)
            routes = manifest_routes(opened)
            transport = GUARDED_WORKER_TRANSPORT if scope["guarded_streams"] else None
            if (opened.get("worker_transport") != transport or not routes or any(
                (replace(route, openrouter_quote=None) if isinstance(route, MemberRoute) else route) != admitted
                for route in routes
            )):
                raise ValueError("The opened reviewers differ from the recorded Darwin route or transport")
        _require_scope_manifest(scope, receipt, effect, opened, arguments)
    return rows[1]["seq"]


def _require_foreground_reads(scope, opened, arguments):
    if scope.get("require_reads", False) != opened.get("foreground_required_reads", False):
        raise ValueError("Required source ranges differ from the recorded parent grant")
    if scope.get("require_reads"):
        count = len(opened["items"])
        approved = validate_foreground_reads(arguments.get("member_required_reads"), count)
        pinned = validate_foreground_reads(opened.get("member_required_reads"), count, admitted=True)
        if [[{key: row[key] for key in ("path", "start", "end")} for row in member] for member in pinned] != approved:
            raise ValueError("Required source ranges differ from the approved parent proposal")


def _require_nested_read_targets(scope, opened, arguments):
    field = "nested_read_targets"
    if field not in arguments and field not in opened:
        return
    if (not scope.get(field) or field not in arguments or opened.get(field) != arguments[field]
            or "resume_agent_ids" in arguments or continuation_records(opened)):
        raise ValueError("Nested source targets differ from the approved parent proposal.")
    validate_nested_read_targets(arguments[field])


def _require_worker_tool_schema(scope, opened, arguments):
    policy = scope.get("worker_tool_schema")
    recorded = opened.get("worker_tool_schema", {})
    if "member_tool_schema_eager" in arguments:
        continued = len(continuation_records(opened))
        choices = normalize_member_eager_tools(arguments["member_tool_schema_eager"], len(opened["items"]) - continued)
        if any(choice is not None for choice in choices):
            if policy is None or recorded != {**policy, "member_tool_schema_eager": [None] * continued + choices}:
                raise ValueError("Swarm initial tools differ from the approved parent proposal")
            return
    if "member_tool_schema_eager" in recorded or (recorded and policy is not None and recorded != policy):
        raise ValueError("Swarm worker tool policy differs from the recorded parent grant")


def _require_worker_engines(scope, opened, arguments):
    recorded = opened.get("member_engines")
    choices = arguments.get("member_engines")
    if recorded is None and choices is None:
        return
    from wairu.sessions.swarm_darwin import darwin_writer_binding, fresh_worker_engines
    from wairu.sessions.swarm_darwin_archive import DEFAULT_FOLLOW_HISTORY_BYTES
    from wairu.sessions.swarm_submissions import admitted_draft_check

    policy = scope.get("darwin_worker_policy")
    continued = len(continuation_records(opened))
    worktrees = arguments.get("member_worktrees")
    count = len(opened["items"])
    if not policy:
        raise ValueError("The recorded parent did not grant Darwin work")
    fresh = fresh_worker_engines(choices, count - continued, worktrees) if choices is not None else [None] * (count - continued)
    bindings = member_worktrees(opened)
    routes = manifest_routes(opened)
    if ("darwin" in fresh or any(recorded or ())) and not routes:
        raise ValueError("A Darwin writer must use an approved route")
    required = required_edit_members(opened)
    expected = [None] * count
    for position, engine in enumerate((recorded or ())[:continued], 1):
        if engine is None:
            continue
        checkout = bindings[position - 1] if bindings else None
        history = engine.get("follow_history") or {}
        if not checkout or checkout["assignment"] not in scope.get("worktree_grants", ()):
            raise ValueError("A continued Darwin writer must use its granted worktree")
        if history.get("max_bytes") != scope.get("darwin_follow_history_bytes", DEFAULT_FOLLOW_HISTORY_BYTES):
            raise ValueError("Darwin continuation history differs from the recorded parent's limit")
        # The continuation claim compares the rest of this descriptor to the exact source engine.
        expected[position - 1] = engine
    for position, engine in enumerate(fresh, continued + 1):
        if engine == "darwin":
            checkout = bindings[position - 1] if bindings else None
            if not checkout or checkout["assignment"] != worktrees[position - continued - 1]:
                raise ValueError("A Darwin writer must use its approved checkout")
            expected[position - 1] = darwin_writer_binding(
                policy, pooled=isinstance(routes[position - 1], CodingPool),
                checked=bool(admitted_draft_check(opened, position)),
                required_edit=position in required, iterations=opened["policy"]["iterations"],
            )
    if (recorded is not None or any(expected)) and recorded != expected:
        raise ValueError("Swarm engines differ from the recorded parent proposal or grant")


def _require_scope_manifest(scope, receipt, effect, opened, arguments):
    if opened.get("member_timeout_seconds") != scope.get("member_timeout_seconds"):
        raise ValueError("Reviewer time limit differs from the recorded parent grant")
    if names := scope.get("review_readers"):
        readers = (opened.get("policy") or {}).get("readers", {})
        workspace = Path(receipt.workspace)
        if not isinstance(readers, dict) or sorted(readers) != names or any(
            not isinstance(roots, list) or not roots
            or any(not isinstance(root, str) or not Path(root).resolve().is_relative_to(workspace) for root in roots)
            for roots in readers.values()
        ):
            raise ValueError("Worker readers differ from the recorded workspace grant")
    required = scope.get("required_edit_worktrees", ())
    selections = scope.get("required_worktree_paths", {})
    if required or selections or {"foreground_required_edits", "foreground_required_edit_paths"} & opened.keys():
        assignments = [binding["assignment"] if binding else None for binding in member_worktrees(opened)]
        positions = required_worktree_positions(assignments, set(required) | selections.keys())
        if list(positions) != opened.get("foreground_required_edits", []):
            raise ValueError("Required writer positions differ from the recorded parent grant")
        if worktree_paths_by_member(assignments, selections) != opened.get("foreground_required_edit_paths", {}):
            raise ValueError("Required file edits differ from the recorded parent grant")
        if selections:
            continued = len(continuation_records(opened))
            fresh = assignments[continued:] if assignments else [None] * (len(opened["items"]) - continued)
            requested = arguments.get("member_worktrees", [None] * len(fresh))
            if fresh != requested or any(assignment is not None and assignment not in scope["worktree_grants"]
                                         for assignment in assignments):
                raise ValueError("Worktree assignments differ from the recorded parent proposal or grant")
    if "foreground_draft_checks" in scope or "foreground_draft_checks" in opened:
        fresh, continued = foreground_draft_bindings(
            member_worktrees(opened), scope.get("foreground_draft_checks", {}),
        )
        if bool(fresh or continued) != opened.get("foreground_draft_checks", False) or (
            fresh != opened.get("fresh_draft_checks", {}) or continued != opened.get("continued_draft_checks", {})
        ):
            raise ValueError("Draft checks differ from the recorded foreground grant")
    index = reviewed_index(opened)
    selection = scope.get("code_index")
    collection, generation = parse_review_index(selection) if selection is not None else (None, None)
    if (index and index["collection"]) != collection or (
        generation is not None and (index and index["generation"]) != generation
    ):
        raise ValueError("Worker code index differs from the recorded parent grant")
    admitted_compaction = (opened.get("worker_compaction") or {}).get("policy")
    granted_compaction = scope.get("worker_compaction")
    if admitted_compaction and granted_compaction and "context_reserves" not in granted_compaction:
        # Route defaults may supply reserves when the batch pins provider measurement.
        admitted_compaction = {key: value for key, value in admitted_compaction.items() if key != "context_reserves"}
    if admitted_compaction != granted_compaction:
        raise ValueError("Worker compaction differs from the recorded parent grant")
    if any(opened.get(field) != scope.get(field) for field in (
        "nested_reviewers", "nested_depth", "nested_read_policy", "nested_findings_policy",
    )):
        raise ValueError("Nested capacity, depth or read policy differs from the recorded parent grant")
    if "nested_worker_system" in scope:
        system = scope["nested_worker_system"]
        version = NESTED_WORKER_GUIDANCE_VERSION if system else None
        if (opened.get("nested_worker_system"), opened.get("nested_worker_guidance")) != (system, version):
            raise ValueError("Nested worker guidance differs from the recorded parent grant")
    if opened.get("nested_compaction") != scope.get("nested_compaction"):
        raise ValueError("Nested compaction differs from the recorded parent grant")
    if opened.get("nested_peers") != scope.get("nested_peers"):
        raise ValueError("Nested peer messaging differs from the recorded parent grant")
    if opened.get("nested_peer_group") != scope.get("nested_peer_group"):
        raise ValueError("Nested peer group differs from the recorded parent grant")
    if opened.get("nested_peer_wakes") != scope.get("nested_peer_wakes"):
        raise ValueError("Nested peer wakes differ from the recorded parent grant")
    if scope.get("nested_peers"):
        from wairu.sessions.swarm_peers import peer_grant

        count = len(opened["items"])
        if opened.get("peer_messages") != (peer_grant(range(1, count + 1)) if count > 1 else None):
            raise ValueError("The nested peer root differs from its approved roster")
    if opened.get("task_board") != scope.get("task_board"):
        raise ValueError("Task board differs from the recorded parent grant")
    if "board_tasks" in effect or "spec_board" in opened:
        from wairu.sessions.swarm_task_proposals import SPEC_BOARD_TASKS
        from wairu.spec_board import board_task_selection, validate_board_launch

        binding = opened.get("spec_board")
        validate_board_launch(binding, len(opened["items"]))
        if (scope.get("task_proposals") != SPEC_BOARD_TASKS or not scope.get("task_board")
                or (binding["id"], binding["parent"]) != (scope["task_board"]["id"], receipt.parent)
                or board_task_selection(binding) != effect.get("board_tasks")):
            raise ValueError("The spec roster differs from the parent-approved board task revisions")
        checks = board_draft_bindings(member_worktrees(opened), scope.get("board_draft_checks", {}))
        if opened.get("fresh_draft_checks", {}) != checks:
            raise ValueError("The board writer checks differ from the operator's recorded grant")
    if any(opened.get(field) != scope.get(field) for field in ("worker_preset", "worker_preset_routes")):
        raise ValueError("Worker preset differs from the recorded parent grant")


def _recorded_swarm_tail(db, workspace, parent, effect, after=None):
    batch = effect["batch"]
    stream = db.execute("SELECT workspace,parent,category,tail FROM streams WHERE id=?", (batch,)).fetchone()
    if stream is None:
        return None
    if (stream["workspace"], stream["parent"], stream["category"]) != (workspace, parent, "swarm"):
        raise ValueError("Recorded swarm points outside the parent workspace or session")
    if stream["tail"] == after:
        return None
    record = db.execute("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (batch,)).fetchone()
    if record is None or json.loads(record["body"]).get("parent_effect") != effect:
        raise ValueError("Recorded swarm belongs to a different parent invocation")
    return stream["tail"]


def recorded_swarm_tail(journal, workspace, parent, effect, *, after=None):
    """Read the admitted batch cursor if it has advanced since the prior observation."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        return _recorded_swarm_tail(db, workspace, parent, effect, after)


def recorded_swarm_result(journal, workspace, parent, effect):
    """Return an exact sealed result, an open batch, or an unused admission slot."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        return recorded_swarm_result_in(db, workspace, parent, effect)


def recorded_swarm_result_in(db, workspace, parent, effect):
    """Resolve the sealed result in an existing journal snapshot."""
    batch = effect["batch"]
    if _recorded_swarm_tail(db, workspace, parent, effect) is None:
        return False, None
    close = db.execute(
        """SELECT body FROM events WHERE stream=? AND kind='batch.closed'
           AND json_type(body,'$.coding_result') IS NOT NULL ORDER BY seq LIMIT 1""", (batch,),
    ).fetchone()
    if close is None:
        return True, None
    body = json.loads(close["body"])
    result = body["coding_result"]
    if (not isinstance(result, dict) or result.get("batch_id") != batch
        or result.get("generation") != body["generation"] or type(result.get("ok")) is not bool):
        raise ValueError("Invalid sealed recorded swarm result")
    opened = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (batch,)).fetchone()
    if json.loads(opened["body"]).get("member_memory"):
        from wairu.sessions.swarm_memory import owner_swarm_feedback

        if result != owner_swarm_feedback(result):
            raise ValueError("The saved parent result exposes an owner-only Swarm.")
    return True, result


def darwin_swarm_result(recording, receipt):
    effect = receipt["swarm"]
    if effect != darwin_swarm_effect(recording, receipt["id"], receipt["swarm_arguments"], effect.get("reviewed_routes")):
        raise ValueError("The saved Darwin swarm invocation changed")
    return recorded_swarm_result(
        recording.writer.journal, recording.writer.workspace, recording.opening["swarm_session_id"], effect,
    )


def darwin_swarm_tool_return(report: dict) -> dict:
    if report["ok"]:
        return report
    if report.get("budget_denied"):
        return {"error": "The workspace budget could not reserve the reviewer requests.",
                "ok": False, "result": report}
    return {"error": "Tool 'agent_swarm' reported failure", "ok": False, "result": report}


def darwin_swarm_feedback(result, max_chars, *, report_budget_denials=False):
    """Keep the roster address and useful sibling findings in the parent context."""
    if result.get("status") == "owner_review":
        return result
    feedback = {key: result[key] for key in ("batch_id", "generation", "ok", "count") if key in result}
    members = result.get("members", ())
    if report_budget_denials:
        denied = sum(
            member.get("ok") is False and isinstance(error := member.get("error"), str)
            and error.startswith("budget_denied:") for member in members
        )
        if denied:
            feedback["budget_denied"] = denied
    feedback["members"] = []
    feedback["omitted_members"] = len(members)
    for member in members:
        entry = {key: member[key] for key in ("ordinal", "ok", "state", "summary") if key in member}
        if isinstance(summary := entry.get("summary"), str):
            share = max(0, (max_chars - len(json.dumps(feedback))) // max(1, feedback["omitted_members"]) - 64)
            entry["summary"] = summary if len(summary) <= share else summary[:share] + "…"
        feedback["members"].append(entry)
        if len(json.dumps(feedback, ensure_ascii=False)) > max_chars:
            feedback["members"].pop()
            break
        feedback["omitted_members"] -= 1
    return feedback
