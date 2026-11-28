"""Workflow inspector access through local receipts or a companion socket."""

import asyncio

from wairu.host.client import attach_host
from wairu.host.protocol import HostError
from wairu.sessions.workflow_views import workflow_graph, workflow_timeline


class LocalWorkflowAccess:
    read_only = False

    def __init__(self, store, run_id, captures):
        self.store, self.run_id, self.captures = store, run_id, captures

    async def graph(self):
        return await asyncio.to_thread(workflow_graph, self.store, self.run_id)

    async def approval(self, step, digest, *, review):
        return await asyncio.to_thread(self.store.approval_status, self.run_id, digest, step=step, review=review)

    async def decide(self, step, digest, approved):
        return await self.store.decide_receipt(self.run_id, digest, approved, step=step)

    async def artifact(self, handle, expected, limit):
        record, payload = await asyncio.to_thread(self.store.read_artifact, self.run_id, handle, 0, limit)
        if record["sha256"] != expected:
            raise ValueError("The deliverable differs from the reviewed digest")
        return record, payload

    async def timeline(self, step, child):
        return await asyncio.to_thread(
            workflow_timeline, self.store, self.run_id, step, child, captures=self.captures, recorded_captures=True,
        )

    async def model_traces(self, step, call):
        from wairu.sessions.workflow_model_observation import workflow_model_traces

        scope, captures = await asyncio.to_thread(workflow_model_traces, self.store, self.run_id, step)
        if scope["call_id"] != call:
            raise ValueError("The model capture belongs to a different workflow call")
        return captures


class SocketWorkflowAccess:
    def __init__(self, path, workspace, run_id):
        self.path, self.workspace, self.run_id = path, workspace, run_id
        self.read_only = True

    def _connect(self):
        return attach_host(self.path, workspace=self.workspace, request_timeout=3)

    async def graph(self):
        async with self._connect() as client:
            capabilities = client.hello["capabilities"]
            if "workflow.view" not in capabilities:
                raise HostError("unsupported", "This companion host does not offer workflow attachment")
            result = await client.workflow_view(self.run_id)
            self.read_only = "workflow.approval.decide" not in capabilities
            return {**result, "read_only": self.read_only}

    async def approval(self, step, digest, *, review):
        async with self._connect() as client:
            result = await client.workflow_approval(self.run_id, step, digest, review=review)
            self.read_only = "workflow.approval.decide" not in client.hello["capabilities"]
            return result

    async def decide(self, step, digest, approved):
        async with self._connect() as client:
            return await client.decide_workflow(self.run_id, step, digest, approved=approved)

    async def artifact(self, handle, expected, limit):
        async with self._connect() as client:
            page, data = await client.open_artifact("workflow", self.run_id, handle, limit=limit, expected=expected)
            return page["artifact"], data

    async def timeline(self, step, child):
        async with self._connect() as client:
            return await client.workflow_timeline(self.run_id, step, child)
