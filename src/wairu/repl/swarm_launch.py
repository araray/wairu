"""Submit a detached operator swarm through the existing local job supervisor."""

from __future__ import annotations

import argparse
import asyncio
import shlex
from functools import partial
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
        launch = OperatorSwarmLaunch.for_session(session, arguments)
        return await asyncio.to_thread(launch.queue)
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


def background_swarm_budget(session) -> str | None:
    """Default budget for newly launched reviews in this conversation."""
    swarm = getattr(session, "_swarm", None)
    if getattr(swarm, "enabled", False) is True:
        if budget := getattr(swarm, "budget_id", None):
            return budget
    return getattr(session, "_recorded_budget", None)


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


def _inline_submission(flags, default_route, tasks):
    args = {"description": "Operator review", "prompt_template": "{{item}}", "items": list(tasks)}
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


_LAUNCH_USAGE = ('Use /swarm launch --task "PROMPT" --task "PROMPT" [--model INSTANCE:MODEL ...] [--role ROLE], '
                 'or /swarm launch --manifest PATH. Both accept --budget ID, --preset NAME and --request-id UUID.')


def _launch_flags(arguments):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for flag in ("--manifest", "--budget", "--preset", "--request-id", "--role"):
        parser.add_argument(flag)
    for flag in ("--task", "--model"):
        parser.add_argument(flag, action="append")
    try:
        flags, rest = parser.parse_known_args(shlex.split(arguments))
    except argparse.ArgumentError as exc:
        raise ValueError(_LAUNCH_USAGE) from exc
    manifest_selected = flags.manifest is not None
    if rest or (manifest_selected and (not flags.manifest or flags.task or flags.model or flags.role is not None)):
        raise ValueError(_LAUNCH_USAGE)
    if flags.preset is not None and (flags.model or flags.role is not None):
        raise ValueError("Choose a swarm preset or explicit model and role fields")
    return flags


class OperatorSwarmLaunch:
    """Bind the launch options while the operator writes or submits assignments."""

    def __init__(self, arguments, *, owner, config_path, inherited_budget, default_route=None, session=None):
        self.flags = _launch_flags(arguments)
        self.request = _request_id(self.flags.request_id)
        self.workspace = Path.cwd().resolve()
        self.owner = owner
        self.config_path = config_path
        self.default_route = default_route
        self.budget = self.flags.budget or inherited_budget
        self.session = session

    @classmethod
    def for_session(cls, session, arguments):
        return cls(arguments, owner=session.session_id, config_path=session.config_path,
                   inherited_budget=background_swarm_budget(session), default_route=_conversation_route(session),
                   session=session)

    @property
    def guided(self):
        return self.flags.manifest is None and self.flags.task is None

    def queue(self, assignments=None) -> str:
        if (assignments is not None) != self.guided:
            raise ValueError(_LAUNCH_USAGE)
        path = None
        if self.flags.manifest:
            path = (self.workspace / Path(self.flags.manifest).expanduser()).resolve(strict=True)
            if not path.is_file():
                raise ValueError("Choose a regular file for the swarm manifest.")
            args = read_submission(path, preset=self.flags.preset)
        else:
            tasks = assignments if self.guided else self.flags.task
            args = _inline_submission(self.flags, self.default_route, tasks)
        jobs = ProcessJobs(default_journal(), self.workspace, self.owner)
        submission = OperatorSubmission.bind(jobs.workspace, self.request, args, self.budget)
        receipt = queue_operator_swarm(
            jobs, args, self.request, submission, config_path=self.config_path, budget=self.budget,
            path=path, preset=self.flags.preset, preflight=partial(_require_detached_keys, self.session, jobs, args),
        )
        return _format_launch(receipt, budget=self.budget)


def _require_detached_keys(session, jobs, args):
    from wairu.credentials import CredentialError, session_only_providers

    try:
        private = session_only_providers(session)
    except CredentialError as exc:
        raise ValueError(str(exc)) from None
    if not private:
        return
    from llmcore.routing.models import Target

    from wairu.sessions.swarm_routes import pool_grant, split_route

    grants = _operator_route_grants(session, jobs, args)
    routing = getattr(getattr(session, "_llmcore", None), "routing", None)
    instances = set()
    for route in grants:
        if pool := pool_grant(route):
            if routing is not None:
                for spec in routing.pools().get(pool, ()):
                    target = Target.parse(spec)
                    instances.add((target.instance or target.provider).lower())
        else:
            instances.add(split_route(route)[0].lower())
    blocked = sorted(private & instances)
    if blocked:
        commands = ", ".join(f"/auth save {name}" for name in blocked)
        raise ValueError(f"Background workers cannot use session-only keys for {', '.join(blocked)}. "
                         f"Run {commands} or choose a different worker route.")


def _operator_route_grants(session, jobs, args):
    from wairu.config.resolver import resolve_config
    from wairu.sessions.swarm_submissions import continuation_routes, fresh_routes

    path = getattr(session, "config_path", None)
    if selector := args.get("preset"):
        from wairu.sessions.swarm_presets import (
            preset_grants,
            resolve_swarm_preset,
            worker_profiles,
        )

        runtime = getattr(session, "_grimoire_runtime", None)
        if runtime is None:
            routes = []
        else:
            settings = resolve_config(path, scope="runtime", workspace=Path(jobs.workspace)).values.get("wairu", {})
            preset = resolve_swarm_preset(settings.get("swarm", {}), runtime, selector)
            routes, _ = preset_grants(worker_profiles(preset))
    else:
        config = {} if args.keys() & {"model", "member_models"} else resolve_config(
            path, scope="cli", workspace=Path(jobs.workspace),
        ).values
        routes = fresh_routes(args.copy(), config)
    return [*routes, *continuation_routes(jobs.session_journal, jobs.workspace, args.get("resume_agent_ids", {}))]


def launch_operator_swarm(arguments: str, *, owner: str, config_path, inherited_budget: str | None,
                          default_route: str | None = None) -> str:
    return OperatorSwarmLaunch(arguments, owner=owner, config_path=config_path,
                               inherited_budget=inherited_budget, default_route=default_route).queue()


def _format_launch(receipt, *, budget=None):
    batch = receipt["batch_id"]
    binding = f"\nWorkspace budget {budget}." if budget else ""
    if receipt["state"] == "admitted":
        return f"Swarm {batch} is already admitted. Use /swarm status {batch}.{binding}"
    job = receipt["job_id"]
    return (f"Background swarm {batch} · job {job}{binding}\n"
            f"Use /swarm status {batch} after admission. Use /jobs read {job} stderr for launch errors.")
