"""Submit a detached operator swarm through the existing local job supervisor."""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
from pathlib import Path
from uuid import UUID, uuid4

from llmcore.exceptions import LLMCoreError

from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_follow_up import bind_operator_follow, follow_arguments
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    operator_manifest,
    read_submission,
    validate_submission,
)


async def operator_swarm_command(session, action: str, arguments: str) -> str:
    if action == "launch":
        return await asyncio.to_thread(
            launch_operator_swarm, arguments, owner=session.session_id, config_path=session.config_path,
            inherited_budget=session._recorded_budget, default_route=_conversation_route(session),
        )
    if action == "follow":
        return await asyncio.to_thread(
            follow_operator_swarm, arguments, owner=session.session_id, config_path=session.config_path,
        )
    from wairu.sessions.swarm_view import swarm_batch_report

    return await asyncio.to_thread(swarm_batch_report, action, arguments)


def _conversation_route(session) -> str | None:
    info = session.get_session_info()
    provider, model = info["provider"], info["model"]
    if "default" not in (provider, model):
        return f"{provider}:{model}"
    client = session._llmcore
    if client is None:
        return None
    try:
        active = client.get_provider(None if provider == "default" else provider)
        instance = next((name for name in client.get_available_providers() if client.get_provider(name) is active), None)
    except LLMCoreError:
        return None
    model = active.default_model if model == "default" else model
    if instance and model and model != "default":
        return f"{instance}:{model}"
    return None


def _inline_submission(flags, default_route):
    args = {"description": "Operator review", "prompt_template": "{{item}}", "items": flags.task}
    if flags.role is not None:
        args["role"] = flags.role
    if flags.model and len(flags.model) > 1:
        args["member_models"] = flags.model
    elif flags.model or flags.preset is None:
        route = flags.model[0] if flags.model else default_route
        if route is None:
            raise ValueError("Choose a model with --model INSTANCE:MODEL or a worker preset with --preset NAME.")
        args["model"] = route
    return validate_submission(args, preset=flags.preset)


def _request_id(value):
    try:
        return UUID(value).hex if value is not None else uuid4().hex
    except ValueError:
        raise ValueError("Use a UUID for --request-id.") from None


def follow_operator_swarm(arguments: str, *, owner: str, config_path) -> str:
    usage = 'Use /swarm follow WORKER "INSTRUCTION" [--request-id UUID].'
    fields = shlex.split(arguments)
    if not (len(fields) == 2 or (len(fields) == 4 and fields[2] == "--request-id")):
        raise ValueError(usage)
    request = _request_id(fields[3] if len(fields) == 4 else None)
    args = follow_arguments(*fields[:2])
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    budget, submission = bind_operator_follow(jobs.session_journal, jobs.workspace, args, request)
    return _queue_operator_swarm(jobs, args, request, submission, config_path=config_path, budget=budget)


def launch_operator_swarm(arguments: str, *, owner: str, config_path, inherited_budget: str | None,
                          default_route: str | None = None) -> str:
    usage = ('Use /swarm launch --task "PROMPT" --task "PROMPT" [--model INSTANCE:MODEL ...] [--role ROLE], '
             'or /swarm launch --manifest PATH. Both accept --budget ID, --preset NAME and --request-id UUID.')
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for flag in ("--manifest", "--budget", "--preset", "--request-id", "--role"):
        parser.add_argument(flag)
    for flag in ("--task", "--model"):
        parser.add_argument(flag, action="append")
    try:
        flags, rest = parser.parse_known_args(shlex.split(arguments))
    except argparse.ArgumentError as exc:
        raise ValueError(usage) from exc
    manifest_selected = flags.manifest is not None
    if (rest or manifest_selected == bool(flags.task)
            or (manifest_selected and (not flags.manifest or flags.model or flags.role is not None))):
        raise ValueError(usage)
    request = _request_id(flags.request_id)
    budget = flags.budget or inherited_budget
    path = None
    if flags.manifest:
        path = Path(flags.manifest).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("Choose a regular file for the swarm manifest.")
        args = read_submission(path, preset=flags.preset)
    else:
        args = _inline_submission(flags, default_route)
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    submission = OperatorSubmission.bind(jobs.workspace, request, args, budget)
    return _queue_operator_swarm(jobs, args, request, submission, config_path=config_path, budget=budget,
                                 path=path, preset=flags.preset)


def _queue_operator_swarm(jobs, args, request, submission, *, config_path, budget, path=None, preset=None):
    from wairu.config import llmcore_config_path
    from wairu.plugins.swarm import GENERATION_SECONDS

    batch = submission.batch
    if operator_manifest(jobs.session_journal, jobs.workspace, batch, submission=submission):
        return f"Swarm {batch} is already admitted. Use /swarm status {batch}."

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
    return (f"Background swarm {batch} · job {job['job_id']}\n"
            f"Use /swarm status {batch} after admission. Use /jobs read {job['job_id']} stderr for launch errors.")
