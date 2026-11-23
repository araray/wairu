"""Access the task board locally or through an owner-scoped companion."""

import asyncio

from wairu.host.client import attach_host
from wairu.host.protocol import HostError
from wairu.sessions.swarm_task_proposals import decide_proposal, list_proposals, read_proposal
from wairu.sessions.swarm_task_views import task_history, task_worker_timeline
from wairu.sessions.swarm_tasks import assign_task, read_board, update_task


class LocalBoardAccess:
    read_only = False
    can_review_proposals = True
    can_assign = True

    def __init__(self, journal, workspace, parent, board):
        self.scope = journal, workspace, parent, board

    async def snapshot(self, *, if_at=None):
        return await asyncio.to_thread(read_board, *self.scope, if_at=if_at)

    async def history(self, task, *, before=None, through=None):
        return await asyncio.to_thread(task_history, *self.scope, task, before=before, through=through)

    async def timeline(self, task, sequence):
        return await asyncio.to_thread(task_worker_timeline, *self.scope, task, sequence)

    async def decide(self, task, revision, action, reason):
        return await asyncio.to_thread(update_task, *self.scope, task, revision, action, reason=reason)

    async def assign(self, task, revision, worker_id):
        return await asyncio.to_thread(assign_task, *self.scope, task, revision, worker_id)

    async def proposals(self):
        return await asyncio.to_thread(list_proposals, *self.scope)

    async def proposal(self, identifier):
        return await asyncio.to_thread(read_proposal, *self.scope, identifier)

    async def decide_proposal(self, identifier, digest, action, reason):
        return await asyncio.to_thread(decide_proposal, *self.scope, identifier, digest, action, reason)


class SocketBoardAccess:
    def __init__(self, path, workspace, parent, board):
        self.path, self.workspace = path, workspace
        self.scope = {"parent": parent, "board_id": board}
        self.read_only = True
        self.can_review_proposals = False
        self.can_assign = False

    def _connect(self):
        return attach_host(self.path, workspace=self.workspace, request_timeout=3)

    async def _read(self, name, **params):
        async with self._connect() as client:
            method = f"swarm.board.{name}"
            if method not in client.hello["capabilities"]:
                raise HostError("unsupported", "This companion host does not offer task board inspection")
            result = await client.swarm_board_view(name, **self.scope, **params)
            capabilities = client.hello["capabilities"]
            self.read_only = "swarm.board.decide" not in capabilities
            self.can_review_proposals = "swarm.board.decide_proposal" in capabilities
            self.can_assign = "swarm.board.assign" in capabilities
            return result

    async def snapshot(self, *, if_at=None):
        return await self._read("view", **({"if_at": if_at} if if_at is not None else {}))

    async def history(self, task, *, before=None, through=None):
        return await self._read("history", task_id=task, **({"before": before} if before is not None else {}),
                                **({"through": through} if through is not None else {}))

    async def timeline(self, task, sequence):
        return await self._read("timeline", task_id=task, sequence=sequence)

    async def decide(self, task, revision, action, reason):
        async with self._connect() as client:
            return await client.call("swarm.board.decide", **self.scope, task_id=task, revision=revision,
                                     action=action, reason=reason)

    async def proposals(self):
        return await self._read("proposals")

    async def assign(self, task, revision, worker_id):
        async with self._connect() as client:
            return await client.call("swarm.board.assign", **self.scope, task_id=task, revision=revision,
                                     worker_id=worker_id)

    async def proposal(self, identifier):
        return await self._read("proposal", proposal_id=identifier)

    async def decide_proposal(self, identifier, digest, action, reason):
        async with self._connect() as client:
            return await client.call("swarm.board.decide_proposal", **self.scope, proposal_id=identifier,
                                     digest=digest, action=action, reason=reason)
