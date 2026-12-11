"""Conversation binding and exact receipts for llmcore managed executions."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any

from wairu.plugins.workspace import write_new_private_file
from wairu.sessions.managed_source import capture_source, valid_snapshot

START_MANAGED_JOB = "start_managed_job"
MANAGED_SOURCE_READ = "read_managed_source"
MANAGED_ARTIFACT_LIST = "list_managed_artifacts"
MANAGED_ARTIFACT_READ = "read_managed_artifact"
MANAGED_ARTIFACT_TOOLS = frozenset({MANAGED_ARTIFACT_LIST, MANAGED_ARTIFACT_READ})
MANAGED_JOB_READS = frozenset({"read_managed_job", "wait_managed_job", MANAGED_SOURCE_READ}) | MANAGED_ARTIFACT_TOOLS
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
        common = {"image": image, "scope": scope, "root": self.settings.get("workspace_root", "/tmp")}
        if "ssh" in self.settings:
            try:
                from llmcore.agents.sandbox.managed_ssh import DockerSSHConfig
            except ImportError as exc:
                raise ManagedJobError("Use an llmcore build with managed Docker over SSH.") from exc
            if "socket_path" in self.settings:
                raise ManagedJobError("Set the remote Docker socket path inside the managed SSH table.")
            target = DockerSSHConfig.from_config(self.settings["ssh"])
            async with DockerManagedExecution.connect_ssh(target=target, **common) as backend:
                yield backend
            return
        backend = await asyncio.to_thread(
            DockerManagedExecution.connect, socket_path=self.settings.get("socket_path", "/var/run/docker.sock"), **common,
        )
        try:
            yield backend
        finally:
            await backend.close()

    async def prepare(self, operation_key, arguments):
        async with self.backend() as backend:
            _, review, _ = await self._prepare(backend, operation_key, arguments)
            return review

    async def _prepare(self, backend, operation_key, arguments, *, saved_source=None):
        from llmcore.agents.sandbox.managed import ProcessRequest

        args = launch_arguments(arguments)
        if any(rule in shlex.join(args["argv"]) for rule in self.settings.get(
            "blocked_commands", ("rm -rf /", ":(){ :|:& };:"),
        )):
            raise ManagedJobError("Command matches a blocked shell pattern.")
        env = backend.describe_environment()
        if not getattr(env, "image_id", None) or not callable(getattr(backend, "lookup_start", None)):
            raise ManagedJobError("The llmcore Docker backend lacks verified managed admissions.")
        fields = {k: v for k, v in args.items() if k != "git_ref"}
        if fields.get("artifacts") and not getattr(env, "artifact_root", None):
            raise ManagedJobError("The llmcore Docker backend lacks retained job artifacts.")
        source = archive = None
        root = env.workspace_root
        if ref := args.get("git_ref"):
            if not (root := getattr(env, "snapshot_root", None)):
                raise ManagedJobError("The llmcore Docker backend lacks staged workspaces.")
            from llmcore.agents.sandbox.managed import WorkspaceInput

            if saved_source is None:
                source, archive = await capture_source(
                    self.workspace, ref, allowed_dirs=self.settings.get("files_allowed_dirs", ()),
                )
            else:
                source = saved_source
            fields["workspace"] = WorkspaceInput(**{k: v for k, v in source.items() if k != "file_count"})
        request = ProcessRequest(operation_key=operation_key, environment_revision=env.revision, **fields)
        review = {
            "target": {
                "backend": env.backend, "environment_id": env.id, "environment_revision": env.revision,
                "workspace_root": root, "image_id": env.image_id,
            },
            "arguments": {"operation_key": operation_key, **args},
            "request_sha256": backend.request_fingerprint(request),
        }
        if args.get("artifacts"):
            review["target"]["artifact_root"] = env.artifact_root
        if (ssh := getattr(env, "ssh", None)) is not None:
            review["target"]["ssh"] = asdict(ssh)
        if source is not None:
            review["source"] = source
        return request, review, archive

    async def start(self, operation_key, arguments):
        async with self.backend() as backend:
            request, review, archive = await self._prepare(backend, operation_key, arguments)
            handle = await _start(backend, request, archive)
            return {"handle": asdict(handle), **({"source": review["source"]} if "source" in review else {})}

    async def launch(self, operation_key, arguments, review, *, recover=False):
        async with self.backend() as backend:
            request, current, archive = await self._prepare(
                backend, operation_key, arguments, saved_source=review.get("source") if recover else None,
            )
            if current != review:
                raise ManagedJobError("The managed target or command changed since approval.")
            handle = await (backend.lookup_start(request) if recover else _start(backend, request, archive))
            if handle is None:
                raise ManagedJobError("No matching Docker admission was found.")
            return {**asdict(handle), "owner": self.owner, **({"source": review["source"]} if "source" in review else {})}


async def _start(backend, request, archive):
    return await backend.start_process(request, archive=archive) if archive is not None else await backend.start_process(request)


def launch_arguments(arguments):
    if set(arguments) - ({"argv", "git_ref", "artifacts"} | _DEFAULTS.keys()):
        raise ManagedJobError("The managed launch accepts argv, cwd, timeout_seconds, output_limit, git_ref and artifacts.")
    argv = arguments.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
        raise ManagedJobError("Supply a nonempty executable and argument array.")
    ref = arguments.get("git_ref", "")
    if not isinstance(ref, str) or (ref and (not ref.isprintable() or len(ref) > 128)):
        raise ManagedJobError("Use a Git ref or commit of up to 128 characters.")
    artifacts = arguments.get("artifacts")
    if artifacts is not None and (not isinstance(artifacts, list) or not all(isinstance(path, str) for path in artifacts)):
        raise ManagedJobError("Declare artifact paths as an array of relative names.")
    return {"argv": argv, **{key: arguments.get(key, value) for key, value in _DEFAULTS.items()},
            **({"git_ref": ref} if ref else {}), **({"artifacts": artifacts} if artifacts else {})}


def valid_review(review, key, arguments):
    if not isinstance(review, dict):
        return False
    try:
        args = launch_arguments(arguments)
    except ManagedJobError:
        return False
    fields = {"target", "arguments", "request_sha256"}
    if "git_ref" in args:
        fields.add("source")
        if not valid_snapshot(review.get("source")):
            return False
    if set(review) != fields:
        return False
    target = review["target"]
    target_fields = {"backend", "environment_id", "environment_revision", "workspace_root", "image_id"}
    if args.get("artifacts"):
        target_fields.add("artifact_root")
    if isinstance(target, dict) and "ssh" in target:
        target_fields.add("ssh")
        if not _valid_ssh_target(target["ssh"]):
            return False
    if (
        not isinstance(target, dict)
        or set(target) != target_fields
        or target["backend"] != "docker"
        or not isinstance(target["workspace_root"], str) or not target["workspace_root"].startswith("/")
        or ("artifact_root" in target and (
            not isinstance(target["artifact_root"], str) or not target["artifact_root"].startswith("/")
        ))
        or not isinstance(target["image_id"], str) or not target["image_id"].startswith("sha256:")
        or not all(isinstance(value, str) and _HASH.fullmatch(value) for value in (
            target["environment_id"], target["environment_revision"], target["image_id"][7:], review["request_sha256"],
        ))
    ):
        return False
    return review["arguments"] == {"operation_key": key, **args}


def _valid_ssh_target(target):
    return (
        isinstance(target, dict) and set(target) == {"host", "port", "user", "socket_path", "known_hosts_sha256"}
        and type(target["port"]) is int and 1 <= target["port"] <= 65535
        and all(isinstance(target[field], str) and target[field].isprintable() for field in ("host", "user", "socket_path"))
        and target["socket_path"].startswith("/")
        and isinstance(target["known_hosts_sha256"], str) and bool(_HASH.fullmatch(target["known_hosts_sha256"]))
    )


def valid_admission(job, review, owner):
    fields = {"operation_key", "environment_id", "environment_revision", "generation", "owner"}
    if "source" in review:
        fields.add("source")
    return (
        isinstance(job, dict) and set(job) == fields and job.get("source") == review.get("source")
        and job["owner"] == owner
        and job["operation_key"] == review["arguments"]["operation_key"]
        and job["environment_id"] == review["target"]["environment_id"]
        and job["environment_revision"] == review["target"]["environment_revision"]
        and isinstance(job["generation"], str) and _HASH.fullmatch(job["generation"]) is not None
    )


def review_arguments(review):
    return {"target": review["target"], **review["arguments"],
            **({"source": review["source"]} if "source" in review else {})}


async def find_managed_job(backend, operation_key, generation=_UNBOUND_GENERATION):
    status = await backend.lookup_operation(operation_key)
    if status is None:
        raise ManagedJobError("No managed job found for this operation key in the configured workspace.")
    if generation is not _UNBOUND_GENERATION and status.handle.generation != generation:
        raise ManagedJobError("The managed job generation changed.")
    return status


async def list_managed_artifacts(backend, operation_key, generation):
    if not callable(list_artifacts := getattr(backend, "list_artifacts", None)):
        raise ManagedJobError("The llmcore Docker backend lacks retained job artifacts.")
    status = await find_managed_job(backend, operation_key, generation)
    return {"handle": asdict(status.handle), "artifacts": [asdict(row) for row in await list_artifacts(status.handle)]}


async def read_managed_artifact(backend, operation_key, generation, path):
    if not callable(read_artifact := getattr(backend, "read_artifact", None)):
        raise ManagedJobError("The llmcore Docker backend lacks retained job artifacts.")
    status = await find_managed_job(backend, operation_key, generation)
    return status.handle, await read_artifact(status.handle, path)


async def publish_managed_artifact(content, destination, expected_sha256=None):
    if expected_sha256 is not None and expected_sha256 != content.receipt.sha256:
        raise ManagedJobError("The artifact SHA-256 differs from the expected digest.")
    await asyncio.to_thread(write_new_private_file, destination, content.data)
