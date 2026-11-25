"""Submit a detached operator swarm through the existing local job supervisor."""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
from pathlib import Path
from uuid import UUID, uuid4

from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_submissions import OperatorSubmission, operator_manifest, read_submission


async def operator_swarm_command(session, action: str, arguments: str) -> str:
    if action == "launch":
        return await asyncio.to_thread(
            launch_operator_swarm, arguments, owner=session.session_id, config_path=session.config_path,
            inherited_budget=session._recorded_budget,
        )
    from wairu.sessions.swarm_view import swarm_batch_report

    return await asyncio.to_thread(swarm_batch_report, action, arguments)


def launch_operator_swarm(arguments: str, *, owner: str, config_path, inherited_budget: str | None) -> str:
    from wairu.config import llmcore_config_path
    from wairu.plugins.swarm import GENERATION_SECONDS

    usage = "Use /swarm launch --manifest PATH [--budget ID] [--preset NAME] [--request-id UUID]."
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for flag in ("--manifest", "--budget", "--preset", "--request-id"):
        parser.add_argument(flag)
    try:
        flags, rest = parser.parse_known_args(shlex.split(arguments))
    except argparse.ArgumentError as exc:
        raise ValueError(usage) from exc
    if rest or not flags.manifest:
        raise ValueError(usage)
    try:
        request = UUID(flags.request_id).hex if flags.request_id is not None else uuid4().hex
    except ValueError:
        raise ValueError("Use a UUID for --request-id.") from None
    path = Path(flags.manifest).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("Choose a regular file for the swarm manifest.")
    budget = flags.budget or inherited_budget
    args = read_submission(path, preset=flags.preset)
    workspace, journal = str(Path.cwd().resolve()), default_journal()
    submission = OperatorSubmission.bind(workspace, request, args, budget)
    batch = submission.batch
    if operator_manifest(journal, workspace, batch, submission=submission):
        return f"Swarm {batch} is already admitted. Use /swarm status {batch}."

    argv = [sys.executable, "-P", "-c", "from wairu.cli.main import main; main()"]
    if profile := llmcore_config_path(config_path):
        argv.extend(("--config", str(Path(profile).resolve())))
    argv.extend(("swarm", "run", f"--manifest={path}", f"--request-id={request}",
                 f"--expected-submission={submission.sha256}"))
    if flags.preset is not None:
        argv.append(f"--preset={flags.preset}")
    if budget is not None:
        argv.append(f"--budget={budget}")
    job_id = contract_digest({"workspace": workspace, "owner": owner, "swarm_request": request})[:32]
    job = ProcessJobs(journal, workspace, owner).start(
        argv, label=f"Swarm review {batch}", timeout_seconds=GENERATION_SECONDS + 120, job_id=job_id,
        swarm_review={"batch": batch, "sha256": submission.sha256},
    )
    return (f"Background swarm {batch} · job {job['job_id']}\n"
            f"Use /swarm status {batch} after admission. Use /jobs read {job['job_id']} stderr for launch errors.")
