"""Conversation binding and exact receipts for llmcore managed executions."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any

START_MANAGED_JOB = "start_managed_job"
MANAGED_JOB_READS = frozenset({"read_managed_job", "wait_managed_job"})
MANAGED_JOB_TOOLS = MANAGED_JOB_READS | {START_MANAGED_JOB, "stop_managed_job"}
MANAGED_ADOPTED = "managed_admission_reused"
_HASH = re.compile(r"[a-f0-9]{64}")
_DEFAULTS = {"cwd": ".", "timeout_seconds": 60, "output_limit": 512 * 1024}
_UNBOUND_GENERATION = object()


class ManagedJobError(ValueError):
    pass


@dataclass(frozen=True)
class ManagedJobScope:
    settings: dict[str, Any]
    workspace: str
    owner: str | None = None

    @asynccontextmanager
    async def backend(self):
        image = self.settings.get("image")
        if not isinstance(image, str) or not image:
            raise ManagedJobError("Set an explicit image in [wairu.managed_execution].")
        try:
            from llmcore.agents.sandbox.managed_docker import DockerManagedExecution
        except ImportError as exc:
            raise ManagedJobError("Use an llmcore build with managed Docker execution.") from exc

        scope = self.workspace if self.owner is None else json.dumps([self.workspace, self.owner])
        backend = await asyncio.to_thread(
            DockerManagedExecution.connect, image=image, scope=scope,
            root=self.settings.get("workspace_root", "/tmp"),
            socket_path=self.settings.get("socket_path", "/var/run/docker.sock"),
        )
        try:
            yield backend
        finally:
            await backend.close()

    async def prepare(self, operation_key, arguments):
        async with self.backend() as backend:
            return self._prepare(backend, operation_key, arguments)[1]

    def _prepare(self, backend, operation_key, arguments):
        from llmcore.agents.sandbox.managed import ProcessRequest

        args = launch_arguments(arguments)
        if any(rule in shlex.join(args["argv"]) for rule in self.settings.get(
            "blocked_commands", ("rm -rf /", ":(){ :|:& };:"),
        )):
            raise ManagedJobError("Command matches a blocked shell pattern.")
        env = backend.describe_environment()
        if not getattr(env, "image_id", None) or not callable(getattr(backend, "lookup_start", None)):
            raise ManagedJobError("The llmcore Docker backend lacks verified managed admissions.")
        request = ProcessRequest(operation_key=operation_key, environment_revision=env.revision, **args)
        return request, {
            "target": {
                "backend": env.backend, "environment_id": env.id, "environment_revision": env.revision,
                "workspace_root": env.workspace_root, "image_id": env.image_id,
            },
            "arguments": {"operation_key": operation_key, **args},
            "request_sha256": backend.request_fingerprint(request),
        }

    async def launch(self, operation_key, arguments, review, *, recover=False):
        async with self.backend() as backend:
            request, current = self._prepare(backend, operation_key, arguments)
            if current != review:
                raise ManagedJobError("The managed target or command changed since approval.")
            handle = await (backend.lookup_start(request) if recover else backend.start_process(request))
            if handle is None:
                raise ManagedJobError("No matching Docker admission was found.")
            return {**asdict(handle), "owner": self.owner}


def launch_arguments(arguments):
    if set(arguments) - ({"argv"} | _DEFAULTS.keys()):
        raise ManagedJobError("The managed launch accepts argv, cwd, timeout_seconds and output_limit.")
    argv = arguments.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
        raise ManagedJobError("Supply a nonempty executable and argument array.")
    return {"argv": argv, **{key: arguments.get(key, value) for key, value in _DEFAULTS.items()}}


def valid_review(review, key, arguments):
    if not isinstance(review, dict) or set(review) != {"target", "arguments", "request_sha256"}:
        return False
    target = review["target"]
    if (
        not isinstance(target, dict)
        or set(target) != {"backend", "environment_id", "environment_revision", "workspace_root", "image_id"}
        or target["backend"] != "docker"
        or not isinstance(target["workspace_root"], str) or not target["workspace_root"].startswith("/")
        or not isinstance(target["image_id"], str) or not target["image_id"].startswith("sha256:")
        or not all(isinstance(value, str) and _HASH.fullmatch(value) for value in (
            target["environment_id"], target["environment_revision"], target["image_id"][7:], review["request_sha256"],
        ))
    ):
        return False
    try:
        return review["arguments"] == {"operation_key": key, **launch_arguments(arguments)}
    except ManagedJobError:
        return False


def valid_admission(job, review, owner):
    return (
        isinstance(job, dict) and set(job) == {
            "operation_key", "environment_id", "environment_revision", "generation", "owner",
        }
        and job["owner"] == owner
        and job["operation_key"] == review["arguments"]["operation_key"]
        and job["environment_id"] == review["target"]["environment_id"]
        and job["environment_revision"] == review["target"]["environment_revision"]
        and isinstance(job["generation"], str) and _HASH.fullmatch(job["generation"]) is not None
    )


def review_arguments(review):
    return {"target": review["target"], **review["arguments"]}


async def find_managed_job(backend, operation_key, generation=_UNBOUND_GENERATION):
    status = await backend.lookup_operation(operation_key)
    if status is None:
        raise ManagedJobError("No managed job found for this operation key in the configured workspace.")
    if generation is not _UNBOUND_GENERATION and status.handle.generation != generation:
        raise ManagedJobError("The managed job generation changed.")
    return status
