"""Submit a detached operator swarm through the existing local job supervisor."""

from __future__ import annotations

import argparse
import asyncio
import shlex
from pathlib import Path
from uuid import UUID, uuid4

from llmcore.exceptions import LLMCoreError

from wairu.sessions.journal import default_journal
from wairu.sessions.operator_swarm_jobs import (
    queue_operator_swarm,
    queue_swarm_follow,
    queue_swarm_retry,
)
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_retry import parse_retry_options
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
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
    if action == "retry":
        return await asyncio.to_thread(
            retry_operator_swarm, arguments, owner=session.session_id, config_path=session.config_path,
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
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    return _format_launch(queue_swarm_follow(jobs, *fields[:2], request, config_path=config_path))


def retry_operator_swarm(arguments: str, *, owner: str, config_path) -> str:
    fields = arguments.split()
    options = parse_retry_options(fields[1:])
    if not fields or not {"generation", "members"} <= options.keys() or options.get("restart"):
        raise ValueError("Use /swarm retry BATCH --generation G --member N [--member N ...] [--retry-unknown].")
    try:
        batch = UUID(fields[0]).hex
    except ValueError:
        raise ValueError("Use the batch ID shown in /tasks or /swarm status.") from None
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    receipt = queue_swarm_retry(
        jobs, batch, options["generation"], options["members"], options.get("retry_unknown", False),
        uuid4().hex, config_path=config_path,
    )
    job = receipt["job_id"]
    return (f"Background retry queued for swarm {batch} · job {job}\n"
            f"Use /swarm status {batch} for progress or /jobs read {job} stderr for errors.")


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
    return _format_launch(queue_operator_swarm(jobs, args, request, submission, config_path=config_path, budget=budget,
                                               path=path, preset=flags.preset))


def _format_launch(receipt):
    batch = receipt["batch_id"]
    if receipt["state"] == "admitted":
        return f"Swarm {batch} is already admitted. Use /swarm status {batch}."
    job = receipt["job_id"]
    return (f"Background swarm {batch} · job {job}\n"
            f"Use /swarm status {batch} after admission. Use /jobs read {job} stderr for launch errors.")
