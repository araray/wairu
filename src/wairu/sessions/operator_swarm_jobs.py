"""Admit exact operator review assignments through the local job supervisor."""

from __future__ import annotations

import sys
from pathlib import Path

from wairu.config import llmcore_config_path
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_follow_up import bind_operator_follow, follow_arguments
from wairu.sessions.swarm_submissions import operator_manifest


def queue_swarm_follow(jobs, worker, instruction, request, *, config_path, expected=None):
    args = follow_arguments(worker, instruction)
    budget, submission = bind_operator_follow(jobs.session_journal, jobs.workspace, args, request, expected=expected)
    return queue_operator_swarm(jobs, args, request, submission, config_path=config_path, budget=budget)


def queue_operator_swarm(jobs, args, request, submission, *, config_path, budget, path=None, preset=None):
    from wairu.plugins.swarm import GENERATION_SECONDS

    batch = submission.batch
    if operator_manifest(jobs.session_journal, jobs.workspace, batch, submission=submission):
        return {"batch_id": batch, "state": "admitted"}

    argv = [sys.executable, "-P", "-c", "from wairu.cli.main import main; main()"]
    if profile := llmcore_config_path(config_path):
        argv.extend(("--config", str(Path(profile).resolve())))
    argv.extend(("swarm", "run"))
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
