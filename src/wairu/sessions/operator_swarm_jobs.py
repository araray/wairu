"""Admit exact operator review assignments through the local job supervisor."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from wairu.config import llmcore_config_path
from wairu.credentials import (
    CredentialError,
    DetachedReviewCredentialsError,
    session_only_providers,
)
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.journal import contract_digest
from wairu.sessions.process_jobs import JobError, job_command_digest
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_follow_up import bind_operator_follow, follow_arguments
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import (
    can_restart_changed_writer,
    coordinator_available,
    select_retry_members,
    unknown_retry_selection,
    validate_restart_checkout,
)
from wairu.sessions.swarm_routes import (
    MemberRoute,
    WorkerRoute,
    configured_pool_routing,
    manifest_routes,
    operator_recovery_routes,
    pool_grant,
    split_worker_route,
)
from wairu.sessions.swarm_submissions import operator_manifest, require_operator_profile


def require_detached_credentials(session, routes: Callable[[], Iterable[str | WorkerRoute]]) -> None:
    """Check only the current credential source, before opening a job or vault."""
    try:
        private = session_only_providers(session)
    except CredentialError as exc:
        raise DetachedReviewCredentialsError(str(exc)) from None
    if not private:
        return

    from llmcore.routing.models import Target

    pools = None
    instances = set()
    for route in routes():
        if isinstance(route, CodingPool):
            instances.update(offer["instance"].lower() for offer in route.offers)
        elif isinstance(route, MemberRoute):
            instances.add((route.instance or split_worker_route(route.grant)[0]).lower())
        elif pool := pool_grant(route):
            if pools is None:
                try:
                    pools = configured_pool_routing(getattr(session, "config_path", None)).pools()
                except ValueError as exc:
                    raise DetachedReviewCredentialsError("Could not read provider pools for the background job.") from exc
            if pool not in pools:
                raise DetachedReviewCredentialsError(f"Configure the pool {pool} before queuing a background job.")
            for spec in pools[pool]:
                target = Target.parse(spec)
                instances.add((target.instance or target.provider).lower())
        else:
            instances.add(split_worker_route(route)[0].lower())
    blocked = sorted(private & instances)
    if blocked:
        commands = ", ".join(f"/auth save {name}" for name in blocked)
        raise DetachedReviewCredentialsError(
            f"Background workers cannot use session-only keys for {', '.join(blocked)}. "
            f"Run {commands} before queuing work on those routes."
        )


def _swarm_argv(config_path, action):
    argv = [sys.executable, "-P", "-c", "from wairu.cli.main import main; main()"]
    if profile := llmcore_config_path(config_path):
        argv.extend(("--config", str(Path(profile).resolve())))
    return [*argv, "swarm", action]


def pinned_follow_routes(journal, workspace, submission):
    for pin in submission.source_pins or ():
        batch, ordinal = member_ref(pin["source_id"])
        opening = operator_manifest(journal, workspace, batch)
        if opening is None:
            raise ValueError("The reviewer source is unavailable")
        routes = manifest_routes(opening)
        if ordinal > len(routes) or routes[ordinal - 1] is None:
            raise ValueError("The source worker has no admitted route")
        yield routes[ordinal - 1]


def queue_swarm_follow(jobs, worker, instruction, request, *, config_path, expected=None, credential_session=None,
                       verification=None, expected_pin=None, expected_verification=None, recheck=False, require_edit=False,
                       engine=None, member_timeout=None, draft_check=None, required_paths=(), finish_partial=False):
    args = follow_arguments(worker, instruction, require_edit=require_edit, engine=engine, member_timeout=member_timeout,
                            draft_check=draft_check, required_paths=required_paths, finish_partial=finish_partial)
    budget, submission = bind_operator_follow(
        jobs.session_journal, jobs.workspace, args, request, expected=expected,
        expected_pins=[expected_pin] if expected_pin is not None else None, verification=verification, recheck=recheck,
    )
    if expected_verification is not None and (submission.draft_failure or submission.verification) != expected_verification:
        raise ValueError("The selected verification changed. Reopen the worker's failed checks.")

    def preflight():
        require_detached_credentials(credential_session, lambda: pinned_follow_routes(jobs.session_journal, jobs.workspace, submission))

    receipt = queue_operator_swarm(jobs, args, request, submission, config_path=config_path, budget=budget,
                                   preflight=preflight)
    return {**receipt, "budget_id": budget} if verification is not None else receipt


def queue_operator_swarm(
    jobs, args, request, submission, *, config_path, budget, path=None, preset=None, code_index=None, preflight=None,
    route_scopes=None, large_inline=False, member_timeout=None, stream=False,
):
    from wairu.plugins.swarm import GENERATION_SECONDS

    batch = submission.batch
    if operator_manifest(jobs.session_journal, jobs.workspace, batch, submission=submission):
        return {"batch_id": batch, "state": "admitted"}
    require_operator_profile(config_path)
    if preflight is not None:
        preflight()

    argv = _swarm_argv(config_path, "run")
    job_id = contract_digest({"workspace": jobs.workspace, "owner": jobs.owner, "swarm_request": request})[:32]
    if path is None:
        argv.extend((f"--local-job={job_id}", f"--local-owner={jobs.owner}"))
        if submission.verification:
            argv.append(f"--local-verification={submission.verification_run}")
        if submission.recheck:
            argv.append("--local-recheck")
        if route_scopes:
            argv.append("--expected-route-scopes=" + json.dumps(route_scopes, sort_keys=True, separators=(",", ":")))
    else:
        argv.append(f"--manifest={path}")
        if stream:
            argv.append("--stream")
        for key, value in (submission.worker_generation_budget or {}).items():
            argv.append(f"--{key.replace('_', '-')}={value}")
        if submission.evidence_retry_turns is not None:
            argv.append(f"--evidence-retry-turns={submission.evidence_retry_turns}")
    argv.extend((f"--request-id={request}", f"--expected-submission={submission.sha256}"))
    if path is not None and preset is not None:
        argv.append(f"--preset={preset}")
    if path is not None and code_index is not None:
        argv.append(f"--code-index={code_index}")
    if path is not None and member_timeout is not None:
        argv.append(f"--member-timeout={member_timeout}")
    if budget is not None:
        argv.append(f"--budget={budget}")
    job = jobs.start(
        argv, label=f"Swarm review {batch}", timeout_seconds=GENERATION_SECONDS + 120, job_id=job_id,
        swarm_review={"batch": batch, "sha256": submission.sha256}, swarm_input=args if path is None else None,
        **({"large_swarm_input": True} if large_inline else {}),
    )
    return {"batch_id": batch, "job_id": job["job_id"], "state": "queued"}


def owned_operator_manifest(jobs, batch, *, opening=None):
    if opening is None:
        opening = operator_manifest(jobs.session_journal, jobs.workspace, batch)
    if (opening is not None and (marker := opening["operator_submission"])["version"] != 2
            and jobs.owns_swarm_review(batch, marker["sha256"])):
        return opening
    return None


def queue_swarm_retry(jobs, batch, generation, members, retry_unknown, request, *, config_path, cursor=None,
                      credential_session=None, fresh_members=(), retry_unknown_members=None, checkout_sha256=None):
    """Queue recovery of an owned operator batch from one reviewed roster."""
    from wairu.plugins.swarm import GENERATION_SECONDS

    journal, workspace = jobs.session_journal, jobs.workspace
    if (opening := owned_operator_manifest(jobs, batch)) is None:
        raise ValueError("No matching background swarm in this conversation")
    roster = read_swarm(journal, workspace, batch)
    resend = unknown_retry_selection(members, retry_unknown, retry_unknown_members)
    validate_restart_checkout(checkout_sha256, generation, cursor, members, fresh_members, retry_unknown or resend)
    if cursor is None:
        cursor = roster["through_seq"]
    argv = [*_swarm_argv(config_path, "resume"), batch, f"--generation={generation}", f"--at={cursor}"]
    argv.extend(f"--member={member}" for member in sorted(members))
    argv.extend(f"--restart-member={member}" for member in sorted(fresh_members))
    if retry_unknown:
        argv.append("--retry-unknown")
    argv.extend(f"--retry-unknown-member={member}" for member in sorted(resend))
    if checkout_sha256 is not None:
        argv.append(f"--checkout-sha256={checkout_sha256}")
    label = f"Retry swarm {batch} from generation {generation}"
    seconds = GENERATION_SECONDS + 120
    job_id = contract_digest({"workspace": workspace, "owner": jobs.owner, "swarm_retry": request})[:32]
    try:
        existing = jobs.inspect(job_id)
    except JobError:
        existing = None
    if existing is not None:
        jobs.admission(job_id, command_digest=job_command_digest(argv, workspace, label, seconds), terminal=False)
        return {"batch_id": batch, "job_id": job_id, "state": existing["state"]}
    if (generation, cursor) != (roster["generation"], roster["through_seq"]):
        raise ValueError("Stale swarm cursor or generation. Inspect the current roster before retrying.")
    if not coordinator_available(journal, workspace, batch):
        raise ValueError("This swarm still has an active coordinator")
    selected = select_retry_members(roster, members, retry_unknown,
                                    fresh_members=fresh_members, retry_unknown_members=resend)
    writers = [member for member in selected if member["ordinal"] in fresh_members and member.get("worktree")]
    if fresh_members and (set(fresh_members) - set(members)
                          or not (roster.get("worker_checkpoint") or (roster.get("worker_transport") and writers))):
        raise ValueError("A fresh restart requires selected workers with recorded checkpoints.")
    if checkout_sha256 is not None or writers:
        if (checkout_sha256 is None or len(writers) != 1 or len(selected) != 1 or opening.get("continuations")
                or opening.get("parent_effect") or not can_restart_changed_writer(roster, writers[0])):
            raise ValueError("Use the reviewed command from /swarm recovery to restart a background writer.")
    require_detached_credentials(credential_session, lambda: operator_recovery_routes(opening, selected))
    job = jobs.start(argv, label=label, timeout_seconds=seconds, job_id=job_id)
    return {"batch_id": batch, "job_id": job["job_id"], "state": "queued"}
