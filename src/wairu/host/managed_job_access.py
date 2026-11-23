"""Serve the terminal job view from the owning Docker environment."""

import asyncio
from pathlib import Path

from wairu.plugins.registry import workspace_plugin_config
from wairu.sessions.managed_jobs import ManagedJobError, ManagedJobScope, publish_managed_artifact
from wairu.sessions.process_jobs import JobError


class ManagedJobAccess:
    def __init__(self, scope):
        self.scope = scope

    @classmethod
    def for_session(cls, session):
        if not (owner := getattr(session, "session_id", None)):
            raise ValueError("No open Wairu conversation")
        section = getattr(session, "_wairu_config_section", None)
        settings = workspace_plugin_config(
            section("plugins") if section else {}, managed_execution=section("managed_execution") if section else None,
        ).get("managed_jobs")
        if settings is None:
            raise ValueError("Enable [wairu.managed_execution] to inspect Docker jobs.")
        return cls(ManagedJobScope(settings, str(Path.cwd().resolve()), owner))

    async def list(self, before=None):
        async with self.scope.backend() as backend:
            if not callable(list_operations := getattr(backend, "list_operations", None)):
                raise ManagedJobError("The llmcore Docker backend lacks managed job discovery.")
            return await list_operations(before=before)

    async def inspect(self, handle):
        async with self.scope.backend() as backend:
            status = await backend.wait_process(handle)
            artifacts = ()
            if status.state in {"exited", "cancelled", "timed_out", "failed"}:
                artifacts = await backend.list_artifacts(handle)
            return status, artifacts, backend.describe_environment().image_id

    async def read(self, handle, stream, offset, limit=4096):
        try:
            async with self.scope.backend() as backend:
                page = await backend.read_output(handle, stream, offset, limit)
                status = await backend.wait_process(handle)
        except (ValueError, OSError) as exc:
            raise JobError(str(exc)) from exc
        return {
            "job": {"label": handle.operation_key, "state": status.state, "returncode": status.returncode},
            "gap": None, "offset": page.offset, "next_offset": page.next_offset, "total_bytes": page.available_bytes,
            "eof": page.eof, "dropped_bytes": page.dropped_bytes,
        }, page.data

    async def stop(self, handle):
        async with self.scope.backend() as backend:
            return await backend.cancel_process(handle)

    async def export(self, handle, receipt, path: str):
        destination = Path(self.scope.workspace) / await asyncio.to_thread(Path(path).expanduser)
        async with self.scope.backend() as backend:
            content = await backend.read_artifact(handle, receipt.path)
        await publish_managed_artifact(content, destination, receipt.sha256)
        return destination
