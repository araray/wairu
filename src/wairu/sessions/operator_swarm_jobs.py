"""Admit exact operator review assignments through the local job supervisor."""

from __future__ import annotations

import sys
from pathlib import Path

from wairu.config import llmcore_config_path
from wairu.sessions.journal import contract_digest
from wairu.sessions.process_jobs import JobError, job_command_digest
from wairu.sessions.swarm_follow_up import bind_operator_follow, follow_arguments
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import coordinator_available, select_retry_members
from wairu.sessions.swarm_submissions import operator_manifest


def _swarm_argv(config_path, action):
    argv = [sys.executable, "-P", "-c", "from wairu.cli.main import main; main()"]
    if profile := llmcore_config_path(config_path):
        argv.extend(("--config", str(Path(profile).resolve())))
    return [*argv, "swarm", action]


def queue_swarm_follow(jobs, worker, instruction, request, *, config_path, expected=None):
    args = follow_arguments(worker, instruction)
    budget, submission = bind_operator_follow(jobs.session_journal, jobs.workspace, args, request, expected=expected)
    return queue_operator_swarm(jobs, args, request, submission, config_path=config_path, budget=budget)


def queue_operator_swarm(jobs, args, request, submission, *, config_path, budget, path=None, preset=None, preflight=None):
    from wairu.plugins.swarm import GENERATION_SECONDS

    batch = submission.batch
    if operator_manifest(jobs.session_journal, jobs.workspace, batch, submission=submission):
        return {"batch_id": batch, "state": "admitted"}
    if preflight is not None:
        preflight()

    argv = _swarm_argv(config_path, "run")
    job_id = contract_digest({"workspace": jobs.workspace, "owner": jobs.owner, "swarm_request": request})[:32]
    if path is None:
        argv.extend((f"--local-job={job_id}", f"--local-owner={jobs.owner}"))
    else:
        argv.append(f"--manifest={path}")
    argv.extend((f"--request-id={request}", f"--expected-submission={submission.sha256}"))
    if path is not None and preset is not None:
        argv.append(f"--preset={preset}")
    if budget is not None:
        argv.append(f"--budget={budget}")
    job = jobs.start(
        argv, label=f"Swarm review {batch}", timeout_seconds=GENERATION_SECONDS + 120, job_id=job_id,
        swarm_review={"batch": batch, "sha256": submission.sha256}, swarm_input=args if path is None else None,
    )
    return {"batch_id": batch, "job_id": job["job_id"], "state": "queued"}


def queue_swarm_retry(jobs, batch, generation, members, retry_unknown, request, *, config_path, cursor=None):
    """Queue recovery of an owned operator batch from one reviewed roster."""
    from wairu.plugins.swarm import GENERATION_SECONDS

    journal, workspace = jobs.session_journal, jobs.workspace
    opening = operator_manifest(journal, workspace, batch)
    if (opening is None or (marker := opening["operator_submission"])["version"] == 2
            or not jobs.owns_swarm_review(batch, marker["sha256"])):
        raise ValueError("No matching background swarm in this conversation")
    roster = read_swarm(journal, workspace, batch)
    if cursor is None:
        cursor = roster["through_seq"]
    argv = [*_swarm_argv(config_path, "resume"), batch, f"--generation={generation}", f"--at={cursor}"]
    argv.extend(f"--member={member}" for member in sorted(members))
    if retry_unknown:
        argv.append("--retry-unknown")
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
    select_retry_members(roster, members, retry_unknown)
    job = jobs.start(argv, label=label, timeout_seconds=seconds, job_id=job_id)
    return {"batch_id": batch, "job_id": job["job_id"], "state": "queued"}
